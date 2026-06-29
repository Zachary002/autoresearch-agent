"""Phase P5 tests for the Writer agent."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.agents.writer import _collect_sources, writer_node
from src.graph.state import SharedState
from src.utils.config import get_settings

REQUIRES_KEY = pytest.mark.skipif(
    not get_settings().has_anthropic_key,
    reason="ANTHROPIC_API_KEY not set — skipping live Writer test.",
)


def test_collect_sources_dedups_by_url() -> None:
    records = [
        {"results": [
            {"title": "A", "url": "https://x.com/a"},
            {"title": "A dup", "url": "https://x.com/a"},
        ]},
        {"results": [{"title": "B", "url": "https://x.com/b"}]},
        {"results": []},
    ]
    sources = _collect_sources(records)
    assert [s["url"] for s in sources] == ["https://x.com/a", "https://x.com/b"]


def _sample_state() -> SharedState:
    analysis = {
        "key_findings": [
            {"claim": "UK AI startups raised £6B in 2025.",
             "evidence": "80% YoY increase.",
             "sources": ["https://example.com/a"]},
        ],
        "trends": ["Funding increasingly concentrated in foundation-model startups."],
        "contradictions": [
            {"topic": "2026 total funding", "conflicting_claims": ["£4.5B", "£7.2B"],
             "note": "Sources disagree; methodology differs."},
        ],
        "confidence": "medium",
        "coverage_note": "Limited primary sources.",
    }
    raw_research = [
        {"results": [
            {"title": "AI Funding Tracker", "url": "https://example.com/a", "content": "..."},
            {"title": "Crunchbase", "url": "https://example.com/b", "content": "..."},
        ]},
    ]
    return SharedState(
        query="State of UK AI-startup funding, 2026",
        analysis=analysis,
        raw_research=raw_research,
    )


@REQUIRES_KEY
def test_writer_produces_and_saves_report() -> None:
    before = set(get_settings().output_dir.glob("*.md"))

    patch = writer_node(_sample_state())

    md = patch["report_md"]
    js = patch["report_json"]
    assert md.startswith("# ")
    assert "## Executive Summary" in md
    assert "## Sources" in md
    assert "example.com/a" in md  # sources rendered
    assert js["sections"]  # at least one section
    assert js["sources"]
    assert js["analysis"]["confidence"] == "medium"

    # A new .md file was written to outputs/.
    after = set(get_settings().output_dir.glob("*.md"))
    new_files = after - before
    assert new_files, "Writer did not persist a Markdown file"
    # And it contains the rendered report.
    assert next(iter(new_files)).read_text(encoding="utf-8").startswith("# ")


if __name__ == "__main__":
    test_collect_sources_dedups_by_url()
    print("Writer unit test passed ✅")
