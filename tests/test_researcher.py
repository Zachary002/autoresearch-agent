"""Phase P3 tests for the search tool and Researcher agent.

- Tool/agent degradation without a Tavily key (always runs, no API cost).
- A live test that performs a real Tavily search (skipped unless TAVILY_API_KEY
  and ANTHROPIC_API_KEY are both set).
"""

from __future__ import annotations

import pytest

from src.agents.researcher import ResearchTask, researcher_node
from src.graph.state import SubTask
from src.tools.search import SearchError, search
from src.utils.config import get_settings

REQUIRES_KEYS = pytest.mark.skipif(
    not (get_settings().has_tavily_key and get_settings().has_anthropic_key),
    reason="TAVILY_API_KEY / ANTHROPIC_API_KEY not set — skipping live search test.",
)


def _task() -> ResearchTask:
    return ResearchTask(
        subtask=SubTask(
            id="t1",
            title="UK AI startup funding 2026",
            goal="Find total UK AI startup funding figures for 2026.",
            status="pending",
            findings=[],
        ),
        query="State of UK AI-startup funding, 2026",
    )


def test_search_raises_without_key() -> None:
    if get_settings().has_tavily_key:
        pytest.skip("Tavily key present — degradation path not exercised.")
    with pytest.raises(SearchError):
        search("anything")


def test_researcher_degrades_without_crashing() -> None:
    """No/invalid key → one record with status 'error', graph can continue."""

    patch = researcher_node(_task())
    records = patch["raw_research"]
    assert len(records) == 1
    rec = records[0]
    assert rec["subtask_id"] == "t1"
    if not get_settings().has_tavily_key:
        assert rec["status"] == "error"
        assert rec["results"] == []
        assert rec["error"]


@REQUIRES_KEYS
def test_researcher_real_search() -> None:
    """Live: a real Tavily-backed ReAct loop returns deduplicated sources."""

    patch = researcher_node(_task())
    rec = patch["raw_research"][0]
    assert rec["status"] == "ok"
    assert len(rec["results"]) >= 1
    urls = [r["url"] for r in rec["results"]]
    assert len(urls) == len(set(urls))  # deduplicated by URL
    assert 1 <= rec["rounds"] <= 2


if __name__ == "__main__":
    test_researcher_degrades_without_crashing()
    print("Researcher degradation test passed ✅")
