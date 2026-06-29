"""Researcher Agent — investigates ONE subtask via a ReAct search loop.

Each subtask from the Planner is handled by its own Researcher instance. The
Planner's plan is fanned out with LangGraph's ``Send`` API so the instances run
**in parallel**; their per-subtask records are merged back into ``raw_research``
by that field's ``add`` reducer (fan-in).

ReAct loop (bounded): search → observe → let the LLM judge whether the evidence
is sufficient → if not, search again with a refined query (up to ``MAX_ROUNDS``).
The node never raises: search failures are recorded and the subtask is returned
with ``status="error"`` so the graph keeps moving.
"""

from __future__ import annotations

from typing import Any, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from ..graph.state import RESEARCHER, SubTask, log
from ..tools.search import SearchError, SearchResult, search
from ..utils.llm import get_llm

# Bounded so parallel fan-out across ~5 subtasks stays cheap: at most
# MAX_ROUNDS searches + (MAX_ROUNDS - 1) sufficiency judgements per subtask.
MAX_ROUNDS = 2


class ResearchTask(TypedDict):
    """Payload delivered to a single Researcher instance via ``Send``."""

    subtask: SubTask
    query: str  # the overall research topic (for query context)


class Sufficiency(BaseModel):
    """The LLM's verdict on whether collected evidence answers the subtask."""

    sufficient: bool = Field(description="True if the evidence answers the subtask.")
    refined_query: str = Field(
        default="",
        description="A better search query to fill the gap (empty if sufficient).",
    )
    reason: str = Field(default="", description="One-sentence justification.")


_JUDGE_SYSTEM = """You are the reasoning step of a research agent (the 'Reason'
in ReAct). Given a research subtask and the search results gathered so far,
decide whether the evidence is sufficient to answer the subtask well.
If not, propose ONE refined search query targeting the specific gap.
Be strict: prefer one more focused search over stopping with thin evidence."""


# --- Fan-out dispatcher -----------------------------------------------------


def build_research_tasks(state: dict) -> list[ResearchTask]:
    """Build the ``ResearchTask`` fan-out (used by the router).

    First pass: one task per subtask. On a Supervisor retry, only subtasks that
    don't yet have a solid ('ok') record are re-dispatched — so reruns are cheap
    and targeted, and their fresh records replace the weak ones via the
    ``merge_research`` reducer.
    """

    query = state["query"]
    solved = {
        r["subtask_id"]
        for r in state.get("raw_research", [])
        if r.get("status") == "ok" and r.get("results")
    }
    return [
        ResearchTask(subtask=t, query=query)
        for t in state.get("plan", [])
        if t["id"] not in solved
    ]


# --- ReAct helpers ----------------------------------------------------------


def _initial_query(task: ResearchTask) -> str:
    subtask = task["subtask"]
    return f"{task['query']} — {subtask['title']}"


def _judge_sufficiency(
    subtask: SubTask, results: list[SearchResult]
) -> Sufficiency:
    """Ask the LLM whether the evidence is enough; default to 'stop' on error."""

    evidence = "\n".join(
        f"- {r['title']}: {r['content'][:300]}" for r in results
    ) or "(no results yet)"
    try:
        judge = get_llm(temperature=0.0, max_tokens=512).with_structured_output(
            Sufficiency
        )
        return judge.invoke(
            [
                SystemMessage(content=_JUDGE_SYSTEM),
                HumanMessage(
                    content=(
                        f"Subtask: {subtask['title']}\n"
                        f"Goal: {subtask['goal']}\n\n"
                        f"Evidence collected so far:\n{evidence}"
                    )
                ),
            ]
        )
    except Exception:  # noqa: BLE001 — judging is best-effort; stop if it fails
        return Sufficiency(sufficient=True, reason="judge unavailable")


# --- Node -------------------------------------------------------------------


def researcher_node(task: ResearchTask) -> dict:
    """Research a single subtask and return a one-record ``raw_research`` patch."""

    subtask = task["subtask"]
    collected: dict[str, SearchResult] = {}  # url -> result (dedup across rounds)
    query = _initial_query(task)
    rounds = 0
    err: str | None = None

    for round_idx in range(MAX_ROUNDS):
        rounds += 1
        try:
            results = search(query)
        except SearchError as exc:
            err = str(exc)
            break

        for r in results:
            collected[r["url"]] = r

        # Last allowed round — no point judging further.
        if round_idx == MAX_ROUNDS - 1:
            break

        verdict = _judge_sufficiency(subtask, list(collected.values()))
        if verdict.sufficient:
            break
        if verdict.refined_query:
            query = verdict.refined_query

    results_list = list(collected.values())
    if err and not results_list:
        status = "error"
    elif results_list:
        status = "ok"
    else:
        status = "no_results"

    record: dict[str, Any] = {
        "subtask_id": subtask["id"],
        "title": subtask["title"],
        "goal": subtask["goal"],
        "status": status,
        "rounds": rounds,
        "results": results_list,
        "error": err,
    }

    msg = (
        f"[{subtask['id']}] {subtask['title']}: {status} — "
        f"{len(results_list)} unique source(s) over {rounds} round(s)."
    )
    return {"raw_research": [record], **log(RESEARCHER, msg)}
