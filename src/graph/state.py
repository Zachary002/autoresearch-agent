"""Shared graph state.

The whole system communicates **only** through this state object — agents never
call each other directly. LangGraph merges each node's returned partial dict into
the running state; fields annotated with a *reducer* (``Annotated[list, add]``)
are concatenated rather than overwritten, which is what makes parallel fan-in
(multiple Researcher instances) safe.
"""

from __future__ import annotations

import time
from operator import add
from typing import Annotated, Any, Literal, TypedDict

# --- Vocabulary shared across the graph -------------------------------------

# Node names. Centralised so routing logic and edges never rely on raw strings.
PLANNER = "planner"
RESEARCHER = "researcher"
ANALYST = "analyst"
WRITER = "writer"
SUPERVISOR = "supervisor"

SubTaskStatus = Literal["pending", "in_progress", "done", "failed"]


def merge_research(
    existing: list[dict[str, Any]] | None, new: list[dict[str, Any]] | None
) -> list[dict[str, Any]]:
    """Reducer for ``raw_research``: merge by ``subtask_id``, newest wins.

    This serves two roles at once:
    - **fan-in** — parallel Researcher instances write distinct subtask_ids, all
      of which are kept;
    - **retry** — when the Supervisor re-dispatches a weak subtask, its fresh
      record *replaces* the old one instead of piling up a duplicate.
    """

    by_id: dict[str, dict[str, Any]] = {}
    for record in existing or []:
        by_id[record["subtask_id"]] = record
    for record in new or []:
        by_id[record["subtask_id"]] = record
    return list(by_id.values())


class SubTask(TypedDict):
    """One unit of research produced by the Planner."""

    id: str
    title: str  # e.g. "UK AI-startup funding figures, 2026"
    goal: str  # what answering this subtask should establish
    status: SubTaskStatus
    findings: list[dict[str, Any]]  # filled by the Researcher


class LogEntry(TypedDict):
    """A single step in the reasoning stream, surfaced live in the UI."""

    ts: float
    agent: str
    message: str


class ErrorEntry(TypedDict):
    """A recoverable error captured by an agent (never raised through the graph)."""

    ts: float
    agent: str
    error: str


class SharedState(TypedDict, total=False):
    """The single source of truth passed between every node."""

    # --- Input ---
    query: str  # the raw research topic from the user

    # --- Agent outputs ---
    plan: list[SubTask]  # Planner output
    # Researcher output: merged by subtask_id (fan-in + retry-replace).
    raw_research: Annotated[list[dict[str, Any]], merge_research]
    analysis: dict[str, Any]  # Analyst output
    report_md: str  # Writer output (Markdown)
    report_json: dict[str, Any]  # Writer output (structured)

    # --- Control & observability ---
    current_agent: str  # which agent is active right now (for the UI)
    next_node: str  # Supervisor's routing decision
    retry_count: dict[str, int]  # per-agent rework counter (bounded by MAX_RETRIES)
    degraded: bool  # set when the Supervisor chose graceful degradation
    errors: Annotated[list[ErrorEntry], add]  # accumulated, non-fatal
    logs: Annotated[list[LogEntry], add]  # reasoning stream for the UI


# --- Small constructors -----------------------------------------------------


def log(agent: str, message: str) -> dict[str, list[LogEntry]]:
    """Return a state patch that appends one log line (reducer-friendly)."""

    return {"logs": [LogEntry(ts=time.time(), agent=agent, message=message)]}


def error(agent: str, message: str) -> dict[str, list[ErrorEntry]]:
    """Return a state patch that records one recoverable error."""

    return {"errors": [ErrorEntry(ts=time.time(), agent=agent, error=message)]}


def initial_state(query: str) -> SharedState:
    """Build the starting state for a run."""

    return SharedState(
        query=query,
        plan=[],
        raw_research=[],
        analysis={},
        report_md="",
        report_json={},
        current_agent="",
        next_node="",
        retry_count={},
        degraded=False,
        errors=[],
        logs=[],
    )
