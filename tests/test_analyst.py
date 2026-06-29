"""Phase P4 tests for the Analyst agent.

- An empty-evidence test (no API call): the Analyst must not hallucinate.
- A live test that feeds synthetic research containing a deliberate numeric
  contradiction and asserts the Analyst *flags* it instead of guessing.
"""

from __future__ import annotations

import pytest

from src.agents.analyst import analyst_node
from src.graph.state import SharedState
from src.utils.config import get_settings

REQUIRES_KEY = pytest.mark.skipif(
    not get_settings().has_anthropic_key,
    reason="ANTHROPIC_API_KEY not set — skipping live Analyst test.",
)


def _state_with(records: list[dict]) -> SharedState:
    return SharedState(query="UK AI-startup funding, 2026", raw_research=records)


def test_analyst_no_evidence_does_not_hallucinate() -> None:
    """All-failed research → empty analysis, low confidence, no invented facts."""

    records = [
        {"subtask_id": "t1", "title": "Overview", "status": "error", "results": []},
    ]
    patch = analyst_node(_state_with(records))
    analysis = patch["analysis"]
    assert analysis["key_findings"] == []
    assert analysis["confidence"] == "low"
    assert analysis["coverage_note"]


@REQUIRES_KEY
def test_analyst_flags_contradiction() -> None:
    """Live: two sources give conflicting funding figures → flag, don't pick one."""

    records = [
        {
            "subtask_id": "t1",
            "title": "UK AI startup funding 2026 — total raised",
            "goal": "Find total UK AI startup funding for 2026.",
            "status": "ok",
            "results": [
                {
                    "title": "TechReport A",
                    "url": "https://example.com/a",
                    "content": "UK AI startups raised a total of £4.5 billion in 2026.",
                    "score": 0.9,
                },
                {
                    "title": "TechReport B",
                    "url": "https://example.com/b",
                    "content": "In 2026, total funding for UK AI startups reached £7.2 billion.",
                    "score": 0.88,
                },
            ],
        },
    ]
    patch = analyst_node(_state_with(records))
    analysis = patch["analysis"]

    assert len(analysis["key_findings"]) >= 1
    assert len(analysis["contradictions"]) >= 1  # the £4.5B vs £7.2B conflict
    assert not patch.get("degraded")


if __name__ == "__main__":
    test_analyst_no_evidence_does_not_hallucinate()
    print("Analyst no-evidence test passed ✅")
