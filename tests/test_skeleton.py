"""Phase P1 topology test, kept current as agents became real (P2–P4).

This is an **integration** test: it runs the whole graph once (real Planner /
Researcher / Analyst, plus the remaining stub Writer) and asserts the topology
and state plumbing — not content quality, which the per-agent tests cover. The
single run is shared via a session-scoped fixture so the suite makes one full
pipeline pass rather than one per assertion.

Requires both API keys; skipped otherwise so key-less CI stays green.
"""

from __future__ import annotations

import pytest

from src.graph.state import ANALYST, PLANNER, RESEARCHER, SUPERVISOR, WRITER
from src.utils.config import get_settings
from src.graph.workflow import run

REQUIRES_KEYS = pytest.mark.skipif(
    not (get_settings().has_anthropic_key and get_settings().has_tavily_key),
    reason="API keys not set — skipping full-pipeline integration test.",
)


@pytest.fixture(scope="session")
def pipeline_result():
    return run("State of UK AI-startup funding, 2026")


@REQUIRES_KEYS
def test_pipeline_completes(pipeline_result) -> None:
    final = pipeline_result
    assert len(final["plan"]) >= 1
    # One research record per subtask (fan-out → fan-in).
    assert len(final["raw_research"]) == len(final["plan"])
    # Analyst produced a structured analysis.
    assert "key_findings" in final["analysis"]
    assert "contradictions" in final["analysis"]
    # Writer produced a report.
    assert final["report_md"].startswith("# Research Report")
    assert final["report_json"]["title"]


@REQUIRES_KEYS
def test_routing_order(pipeline_result) -> None:
    agents_seen = [entry["agent"] for entry in pipeline_result["logs"]]

    assert agents_seen[0] == PLANNER
    assert agents_seen.count(SUPERVISOR) == 4  # after plan, research, analysis, write

    worker_order = [a for a in agents_seen if a in {RESEARCHER, ANALYST, WRITER}]
    assert worker_order.count(ANALYST) == 1
    assert worker_order.count(WRITER) == 1
    last_research = max(i for i, a in enumerate(worker_order) if a == RESEARCHER)
    assert worker_order.index(ANALYST) > last_research
    assert worker_order.index(WRITER) > worker_order.index(ANALYST)
