"""Analyst Agent — turns raw research into a verified, structured analysis.

Reads the per-subtask records the Researcher produced and asks Claude to:
- extract concrete data points, each tied to its source URL(s);
- identify trends;
- **cross-validate** and explicitly flag contradictions rather than silently
  picking one number;
- be honest about coverage gaps instead of inventing evidence.

The node never raises; on failure it records the error and returns a minimal
analysis so the Writer still has something to work with.
"""

from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from ..graph.state import ANALYST, SharedState, error, log
from ..utils.llm import get_llm

# Keep the analysis prompt focused and within the output-token budget:
# cap snippet length, and keep only the highest-scoring sources per subtask
# (too many low-signal sources overwhelm the model and truncate its output).
_MAX_SNIPPET_CHARS = 600
_MAX_RESULTS_PER_SUBTASK = 4


# --- Structured-output schema ----------------------------------------------


class DataPoint(BaseModel):
    claim: str = Field(description="A concrete, verifiable finding.")
    evidence: str = Field(description="The supporting detail / figure.")
    sources: list[str] = Field(
        default_factory=list, description="Source URLs backing this claim."
    )


class Contradiction(BaseModel):
    topic: str = Field(description="What the sources disagree about.")
    conflicting_claims: list[str] = Field(
        description="The differing claims, quoted or paraphrased."
    )
    note: str = Field(description="Why they conflict / which is more credible, if clear.")


class Analysis(BaseModel):
    key_findings: list[DataPoint] = Field(default_factory=list)
    trends: list[str] = Field(default_factory=list)
    contradictions: list[Contradiction] = Field(
        default_factory=list,
        description="Conflicts between sources. Flag them — do not resolve by guessing.",
    )
    confidence: str = Field(
        default="low", description="Overall confidence: high | medium | low."
    )
    coverage_note: str = Field(
        default="",
        description="Which subtasks lacked evidence or need more research.",
    )


_SYSTEM_PROMPT = """You are the Analyst in a multi-agent research system. You are
given research findings (search snippets with source URLs), grouped by subtask.

Your job:
1. Extract concrete, verifiable data points. Attach the source URL(s) to each.
2. Identify trends across the findings.
3. CROSS-VALIDATE: when sources disagree (e.g. different figures for the same
   metric), record a contradiction with both claims — do NOT silently pick one.
4. Be honest: if a subtask has weak or no evidence, say so in coverage_note and
   keep confidence low. NEVER invent facts or sources not present in the input.

Ground every claim in the provided evidence."""


# --- Helpers ---------------------------------------------------------------


def _format_research(records: list[dict[str, Any]]) -> tuple[str, int]:
    """Render research records into a prompt block; return (text, n_sources)."""

    blocks: list[str] = []
    n_sources = 0
    for rec in records:
        header = f"### Subtask: {rec.get('title', rec.get('subtask_id'))}"
        status = rec.get("status")
        results = rec.get("results", []) or []
        if not results:
            blocks.append(f"{header}\n(status: {status} — no usable evidence)")
            continue
        # Keep the strongest sources only (Tavily returns a relevance score).
        top = sorted(results, key=lambda r: r.get("score", 0.0), reverse=True)[
            :_MAX_RESULTS_PER_SUBTASK
        ]
        lines = [header]
        for r in top:
            n_sources += 1
            snippet = (r.get("content") or "")[:_MAX_SNIPPET_CHARS]
            lines.append(f"- [{r.get('url')}] {r.get('title')}: {snippet}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks), n_sources


def _empty_analysis(coverage_note: str) -> dict[str, Any]:
    return Analysis(
        key_findings=[],
        trends=[],
        contradictions=[],
        confidence="low",
        coverage_note=coverage_note,
    ).model_dump()


# --- Node ------------------------------------------------------------------


def analyst_node(state: SharedState) -> dict:
    """Analyse ``raw_research`` and return an ``analysis`` state patch."""

    records = state.get("raw_research", [])
    research_text, n_sources = _format_research(records)

    # No evidence at all → don't hallucinate; hand the Writer an honest stub.
    if n_sources == 0:
        analysis = _empty_analysis(
            "No usable evidence was gathered (all searches failed or empty)."
        )
        return {
            "current_agent": ANALYST,
            "analysis": analysis,
            **log(ANALYST, "No evidence to analyse — produced empty analysis."),
        }

    try:
        analyst_llm = get_llm(temperature=0.0, max_tokens=4096).with_structured_output(
            Analysis
        )
        result: Analysis = analyst_llm.invoke(
            [
                SystemMessage(content=_SYSTEM_PROMPT),
                HumanMessage(
                    content=(
                        f"Research topic: {state['query']}\n\n"
                        f"Findings by subtask:\n\n{research_text}"
                    )
                ),
            ]
        )
        analysis = result.model_dump()
        msg = (
            f"Analysed {n_sources} source(s): "
            f"{len(analysis['key_findings'])} findings, "
            f"{len(analysis['contradictions'])} contradiction(s), "
            f"confidence={analysis['confidence']}."
        )
        return {
            "current_agent": ANALYST,
            "analysis": analysis,
            **log(ANALYST, msg),
        }

    except Exception as exc:  # noqa: BLE001 — never crash the graph
        analysis = _empty_analysis(
            f"Analysis failed ({type(exc).__name__}); evidence was available "
            f"but could not be processed."
        )
        return {
            "current_agent": ANALYST,
            "analysis": analysis,
            "degraded": True,
            **error(ANALYST, f"Analysis failed: {exc}"),
            **log(ANALYST, "Analysis failed — emitted minimal analysis."),
        }
