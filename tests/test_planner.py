"""Phase P2 tests for the Planner agent.

Two layers:
- A no-key test that the Planner *degrades* instead of crashing (always runs).
- A live test that exercises real Claude structured output (skipped unless an
  ANTHROPIC_API_KEY is configured, so CI without secrets stays green).
"""

from __future__ import annotations

import pytest

from src.agents.planner import planner_node
from src.graph.state import initial_state
from src.utils.config import get_settings

REQUIRES_KEY = pytest.mark.skipif(
    not get_settings().has_anthropic_key,
    reason="ANTHROPIC_API_KEY not set — skipping live Claude test.",
)


def test_planner_degrades_without_crashing() -> None:
    """With no/invalid key, the node must log an error and return a usable plan."""

    state = initial_state("Some topic the model cannot reach")
    patch = planner_node(state)

    assert len(patch["plan"]) >= 1  # fallback plan keeps the graph alive
    # If the key is missing the call fails and we expect a recorded error.
    if not get_settings().has_anthropic_key:
        assert patch.get("degraded") is True
        assert patch.get("errors")


@REQUIRES_KEY
def test_planner_real_decomposition() -> None:
    """Live: Claude returns a well-formed 3–5 subtask plan."""

    topic = "State of UK AI-startup funding, 2026"
    patch = planner_node(initial_state(topic))

    plan = patch["plan"]
    assert 3 <= len(plan) <= 5
    # Each subtask is fully populated and unique.
    titles = [t["title"] for t in plan]
    assert all(t["title"] and t["goal"] for t in plan)
    assert len(set(titles)) == len(titles)
    assert not patch.get("degraded")


if __name__ == "__main__":
    test_planner_degrades_without_crashing()
    print("Planner degradation test passed ✅ (run pytest for the live test)")
