"""LangGraph wiring: nodes, edges, and the Supervisor router.

Phase P1 uses **stub** node bodies so the whole graph runs end-to-end on fake
data — proving the topology and routing before any real LLM / tool work lands in
P2–P6. Each stub returns a state *patch*; LangGraph merges it (appending to
reducer fields like ``logs`` / ``raw_research``).

Topology (every agent reports back to the Supervisor, which decides what runs
next — this central router is where the "architecture" lives):

    START → planner → supervisor ⇄ {researcher, analyst, writer} → END
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from ..agents.analyst import analyst_node  # P4: real Analyst agent
from ..agents.planner import planner_node  # P2: real Planner agent
from ..agents.researcher import (  # P3: real Researcher agent (parallel)
    build_research_tasks,
    researcher_node,
)
from ..agents.writer import writer_node  # P5: real Writer agent
from ..utils.config import get_settings
from .state import (
    ANALYST,
    PLANNER,
    RESEARCHER,
    SUPERVISOR,
    WRITER,
    SharedState,
    initial_state,
    log,
)

# ---------------------------------------------------------------------------
# Supervisor / Router
# ---------------------------------------------------------------------------


# --- Quality gates ----------------------------------------------------------


def _research_quality(state: SharedState) -> tuple[bool, str]:
    """Pass if at least half the subtasks produced solid ('ok') evidence."""

    records = state.get("raw_research", [])
    if not records:
        return False, "no research yet"
    solid = sum(1 for r in records if r.get("status") == "ok" and r.get("results"))
    total = len(records)
    ok = solid / total >= 0.5
    return ok, f"{solid}/{total} subtasks have solid evidence"


def _analysis_quality(state: SharedState) -> tuple[bool, str]:
    """Fail only if evidence existed but the analysis extracted no findings."""

    analysis = state.get("analysis") or {}
    findings = analysis.get("key_findings", [])
    had_evidence = any(
        r.get("status") == "ok" and r.get("results")
        for r in state.get("raw_research", [])
    )
    if had_evidence and not findings:
        return False, "evidence available but no findings produced"
    return True, f"{len(findings)} findings"


def supervisor_node(state: SharedState) -> dict:
    """Route the workflow, gating quality and bounding rework.

    The progression is research → analysis → writing, but at each hand-off the
    Supervisor checks output quality. If a stage is weak and retries remain
    (``MAX_RETRIES``), it sends that stage back for rework; once the budget is
    spent it degrades gracefully — continuing with what it has and marking the
    run ``degraded`` so the Writer can caveat the report.
    """

    max_retries = get_settings().max_retries
    plan = state.get("plan", [])
    research = state.get("raw_research", [])
    analysis = state.get("analysis")
    report = state.get("report_md")
    retries = dict(state.get("retry_count", {}))
    extra: dict = {}

    research_complete = len(plan) > 0 and len(research) >= len(plan)

    if not research_complete:
        decision, reason = RESEARCHER, "plan ready → dispatch research"

    elif (rq := _research_quality(state)) and not rq[0] and retries.get(
        RESEARCHER, 0
    ) < max_retries:
        retries[RESEARCHER] = retries.get(RESEARCHER, 0) + 1
        extra["retry_count"] = retries
        decision = RESEARCHER
        reason = f"weak research ({rq[1]}) → retry #{retries[RESEARCHER]}"

    elif not analysis:  # falsy: not produced yet ({} from initial_state, or None)
        if not _research_quality(state)[0]:
            extra["degraded"] = True
            reason = "research still weak after retries → degrade & analyse"
        else:
            reason = "research OK → analyse"
        decision = ANALYST

    elif (aq := _analysis_quality(state)) and not aq[0] and retries.get(
        ANALYST, 0
    ) < max_retries:
        retries[ANALYST] = retries.get(ANALYST, 0) + 1
        extra["retry_count"] = retries
        decision = ANALYST
        reason = f"weak analysis ({aq[1]}) → retry #{retries[ANALYST]}"

    elif not report:
        if not _analysis_quality(state)[0]:
            extra["degraded"] = True
            reason = "analysis still weak after retries → degrade & write"
        else:
            reason = "analysis OK → write report"
        decision = WRITER

    else:
        decision, reason = END, "report ready → finish"

    return {
        "current_agent": SUPERVISOR,
        "next_node": decision,
        **extra,
        **log(SUPERVISOR, f"Routing decision: {decision} ({reason})."),
    }


def route_from_supervisor(state: SharedState):
    """Route to the Supervisor's chosen node.

    When the decision is RESEARCHER, fan out: emit one ``Send`` per subtask so
    the Researcher runs in parallel across the whole plan. LangGraph merges each
    instance's ``raw_research`` patch via that field's reducer (fan-in).
    Otherwise return the plain node name (or END).
    """

    nxt = state.get("next_node", END)
    if nxt == RESEARCHER:
        return [Send(RESEARCHER, task) for task in build_research_tasks(state)]
    return nxt


# ---------------------------------------------------------------------------
# Graph assembly
# ---------------------------------------------------------------------------


def build_graph():
    """Construct and compile the StateGraph."""

    graph = StateGraph(SharedState)

    graph.add_node(PLANNER, planner_node)
    graph.add_node(RESEARCHER, researcher_node)
    graph.add_node(ANALYST, analyst_node)
    graph.add_node(WRITER, writer_node)
    graph.add_node(SUPERVISOR, supervisor_node)

    # Entry: plan first, then hand control to the Supervisor.
    graph.add_edge(START, PLANNER)
    graph.add_edge(PLANNER, SUPERVISOR)

    # Every worker reports back to the Supervisor.
    graph.add_edge(RESEARCHER, SUPERVISOR)
    graph.add_edge(ANALYST, SUPERVISOR)
    graph.add_edge(WRITER, SUPERVISOR)

    # The Supervisor fans control out to whichever node it chose.
    graph.add_conditional_edges(
        SUPERVISOR,
        route_from_supervisor,
        {RESEARCHER: RESEARCHER, ANALYST: ANALYST, WRITER: WRITER, END: END},
    )

    return graph.compile()


def run(query: str) -> SharedState:
    """Convenience: build the graph and run it to completion for ``query``."""

    app = build_graph()
    # recursion_limit guards against a mis-wired router looping forever.
    return app.invoke(initial_state(query), config={"recursion_limit": 25})


if __name__ == "__main__":
    final = run("State of UK AI-startup funding, 2026")
    print("\n--- REASONING STREAM ---")
    for entry in final["logs"]:
        print(f"  [{entry['agent']:>10}] {entry['message']}")
    print("\n--- FINAL REPORT (Markdown) ---")
    print(final["report_md"])
