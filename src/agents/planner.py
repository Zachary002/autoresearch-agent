"""Planner Agent — decomposes a research topic into structured subtasks.

This is the first node that actually calls Claude. It uses **structured output**
(a Pydantic schema) so the model returns a typed plan rather than free text we'd
have to parse. The node never raises: on any failure it logs the error and
falls back to a single all-encompassing subtask so the graph can still proceed
(graceful degradation, hardened further by the Supervisor in P6).
"""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from ..graph.state import PLANNER, SharedState, SubTask, error, log
from ..utils.llm import get_llm

# --- Structured-output schema ----------------------------------------------


class SubTaskSpec(BaseModel):
    """One subtask the Planner wants the Researcher to investigate."""

    title: str = Field(description="Short, specific title of the subtask.")
    goal: str = Field(
        description="What answering this subtask should establish — one sentence."
    )


class ResearchPlan(BaseModel):
    """The Planner's decomposition of the user's topic."""

    subtasks: list[SubTaskSpec] = Field(
        description="3 to 5 complementary subtasks that together cover the topic."
    )


SYSTEM_PROMPT = """You are the Planner in a multi-agent market-research system.
Decompose the user's research topic into 3 to 5 complementary subtasks that,
together, give thorough coverage. Good decompositions usually span angles such
as: industry overview, key players, quantitative data (e.g. funding, market
size), recent developments, and forward-looking trends — but adapt to the topic.

Rules:
- Produce between 3 and 5 subtasks. Never fewer than 3, never more than 5.
- Each subtask must be distinct (no overlap) and independently researchable.
- Titles are specific and concrete; goals are a single clear sentence.
- Do not answer the topic yourself — only plan how to research it."""


# --- Helpers ---------------------------------------------------------------


def _to_subtasks(specs: list[SubTaskSpec]) -> list[SubTask]:
    return [
        SubTask(
            id=f"t{i}",
            title=spec.title.strip(),
            goal=spec.goal.strip(),
            status="pending",
            findings=[],
        )
        for i, spec in enumerate(specs, start=1)
    ]


def _fallback_plan(query: str) -> list[SubTask]:
    """Minimal plan used when the LLM call fails, so the graph can continue."""

    return [
        SubTask(
            id="t1",
            title=f"General overview: {query}",
            goal=f"Establish the essential facts and current state of: {query}.",
            status="pending",
            findings=[],
        )
    ]


# --- Node ------------------------------------------------------------------


def planner_node(state: SharedState) -> dict:
    """Run the Planner and return a state patch with the research plan."""

    query = state["query"]
    try:
        planner_llm = get_llm(temperature=0.0).with_structured_output(ResearchPlan)
        plan_obj: ResearchPlan = planner_llm.invoke(
            [
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=f"Research topic: {query}"),
            ]
        )
        # Defensive clamp: enforce the 3–5 contract even if the model strays.
        specs = plan_obj.subtasks[:5]
        if len(specs) < 3:
            # Too few to be a useful plan — treat as a soft failure but keep going.
            subtasks = _to_subtasks(specs) if specs else _fallback_plan(query)
            return {
                "current_agent": PLANNER,
                "plan": subtasks,
                **error(PLANNER, f"Model returned only {len(specs)} subtasks (<3)."),
                **log(PLANNER, f"Planned {len(subtasks)} subtask(s) (below target)."),
            }

        subtasks = _to_subtasks(specs)
        return {
            "current_agent": PLANNER,
            "plan": subtasks,
            **log(
                PLANNER,
                f"Decomposed topic into {len(subtasks)} subtasks: "
                + "; ".join(t["title"] for t in subtasks),
            ),
        }

    except Exception as exc:  # noqa: BLE001 — agents must never crash the graph
        subtasks = _fallback_plan(query)
        return {
            "current_agent": PLANNER,
            "plan": subtasks,
            "degraded": True,
            **error(PLANNER, f"Planning failed ({type(exc).__name__}): {exc}"),
            **log(PLANNER, "Planning failed — using single-subtask fallback plan."),
        }
