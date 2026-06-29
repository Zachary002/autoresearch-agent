"""Phase P6 tests: Supervisor quality gating, bounded retries, degradation.

All pure logic — no API calls — so these run fast and deterministically.
Assumes the default MAX_RETRIES=2.
"""

from __future__ import annotations

from src.agents.researcher import build_research_tasks
from src.graph.state import (
    ANALYST,
    RESEARCHER,
    WRITER,
    SubTask,
    merge_research,
)
from src.graph.workflow import supervisor_node
from langgraph.graph import END


# --- helpers ---------------------------------------------------------------


def _ok(sid: str) -> dict:
    return {"subtask_id": sid, "status": "ok", "results": [{"url": f"u/{sid}"}]}


def _err(sid: str) -> dict:
    return {"subtask_id": sid, "status": "error", "results": []}


def _plan(n: int) -> list[SubTask]:
    return [SubTask(id=f"t{i}", title=f"T{i}", goal="g", status="pending", findings=[])
            for i in range(1, n + 1)]


# --- reducer & fan-out ------------------------------------------------------


def test_merge_research_dedups_and_replaces() -> None:
    existing = [{"subtask_id": "t1", "status": "error", "results": []}]
    new = [_ok("t1"), _err("t2")]
    merged = merge_research(existing, new)
    by_id = {r["subtask_id"]: r for r in merged}
    assert by_id["t1"]["status"] == "ok"  # replaced
    assert by_id["t2"]["status"] == "error"
    assert len(merged) == 2


def test_build_research_tasks_skips_solved() -> None:
    state = {"query": "q", "plan": _plan(3), "raw_research": [_ok("t1"), _err("t2")]}
    tasks = build_research_tasks(state)
    ids = {t["subtask"]["id"] for t in tasks}
    assert ids == {"t2", "t3"}  # t1 solved → skipped


# --- supervisor routing -----------------------------------------------------


def test_dispatches_research_when_incomplete() -> None:
    out = supervisor_node({"plan": _plan(2), "raw_research": []})
    assert out["next_node"] == RESEARCHER


def test_retries_weak_research_within_budget() -> None:
    state = {"plan": _plan(2), "raw_research": [_err("t1"), _err("t2")]}
    out = supervisor_node(state)
    assert out["next_node"] == RESEARCHER
    assert out["retry_count"][RESEARCHER] == 1


def test_degrades_when_research_retries_exhausted() -> None:
    state = {
        "plan": _plan(2),
        "raw_research": [_err("t1"), _err("t2")],
        "retry_count": {RESEARCHER: 2},
    }
    out = supervisor_node(state)
    assert out["next_node"] == ANALYST
    assert out["degraded"] is True


def test_good_research_advances_to_analysis() -> None:
    state = {"plan": _plan(2), "raw_research": [_ok("t1"), _ok("t2")]}
    out = supervisor_node(state)
    assert out["next_node"] == ANALYST
    assert "degraded" not in out


def test_retries_weak_analysis_within_budget() -> None:
    state = {
        "plan": _plan(1),
        "raw_research": [_ok("t1")],
        "analysis": {"key_findings": []},  # evidence existed, no findings → weak
    }
    out = supervisor_node(state)
    assert out["next_node"] == ANALYST
    assert out["retry_count"][ANALYST] == 1


def test_degrades_when_analysis_retries_exhausted() -> None:
    state = {
        "plan": _plan(1),
        "raw_research": [_ok("t1")],
        "analysis": {"key_findings": []},
        "retry_count": {ANALYST: 2},
    }
    out = supervisor_node(state)
    assert out["next_node"] == WRITER
    assert out["degraded"] is True


def test_good_analysis_advances_to_writer() -> None:
    state = {
        "plan": _plan(1),
        "raw_research": [_ok("t1")],
        "analysis": {"key_findings": [{"claim": "x"}]},
    }
    out = supervisor_node(state)
    assert out["next_node"] == WRITER
    assert "degraded" not in out


def test_finishes_when_report_ready() -> None:
    state = {
        "plan": _plan(1),
        "raw_research": [_ok("t1")],
        "analysis": {"key_findings": [{"claim": "x"}]},
        "report_md": "# done",
    }
    out = supervisor_node(state)
    assert out["next_node"] == END


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("Supervisor logic tests passed ✅")
