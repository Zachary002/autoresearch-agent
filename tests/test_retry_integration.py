"""Phase P6 integration test: the retry → degrade loop runs in the real graph.

Fully offline — Planner, search, and Writer are monkeypatched so no API/network
is touched. The Analyst is left real (it short-circuits to an empty analysis
when there's no evidence, with no API call). This verifies the *graph* actually
retries weak research up to the budget and then degrades gracefully.
"""

from __future__ import annotations

import src.agents.researcher as researcher_mod
import src.graph.workflow as wf
from src.graph.state import SubTask, log
from src.tools.search import SearchError


def test_graph_retries_then_degrades(monkeypatch) -> None:
    # Fixed 2-subtask plan (no Planner LLM call).
    def fake_planner(state):
        plan = [
            SubTask(id="t1", title="A", goal="g", status="pending", findings=[]),
            SubTask(id="t2", title="B", goal="g", status="pending", findings=[]),
        ]
        return {"current_agent": "planner", "plan": plan, **log("planner", "stub plan")}

    # Every search fails → every Researcher returns an 'error' record.
    def failing_search(query, max_results=None):
        raise SearchError("forced failure")

    # Deterministic Writer (no Writer LLM call).
    def fake_writer(state):
        return {
            "current_agent": "writer",
            "report_md": "# Research Report: stub",
            "report_json": {"title": state["query"]},
            **log("writer", "stub report"),
        }

    monkeypatch.setattr(wf, "planner_node", fake_planner)
    monkeypatch.setattr(wf, "writer_node", fake_writer)
    monkeypatch.setattr(researcher_mod, "search", failing_search)

    final = wf.run("offline retry test")

    # Research was retried up to the budget (MAX_RETRIES=2), then degraded.
    assert final["retry_count"]["researcher"] == 2
    assert final["degraded"] is True
    # The graph still finished with a report despite total search failure.
    assert final["report_md"].startswith("# Research Report")
    # Each subtask still has exactly one record (reducer dedup held under retries).
    assert len(final["raw_research"]) == len(final["plan"]) == 2


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__, "-q"]))
