"""Writer Agent — turns the Analyst's structured analysis into a report.

Produces two artefacts from one LLM pass:
- a polished **Markdown** report (Executive Summary + sections + caveats + a
  deduplicated sources list), and
- a **JSON** structured version (same content + metadata) for downstream use.

Both are written to ``outputs/`` with a timestamped, slugified filename. The
node never raises: if the LLM call fails it assembles a minimal report from the
analysis so the run still yields a usable artefact.
"""

from __future__ import annotations

import json
import re
import time
from datetime import datetime, timezone
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from ..graph.state import WRITER, SharedState, error, log
from ..utils.config import get_settings
from ..utils.llm import get_llm


# --- Structured-output schema ----------------------------------------------


class ReportSection(BaseModel):
    heading: str = Field(description="Section title.")
    body: str = Field(description="Section prose (Markdown allowed, no headings).")


class Report(BaseModel):
    title: str = Field(description="Report title.")
    executive_summary: str = Field(description="3–6 sentence executive summary.")
    sections: list[ReportSection] = Field(
        description="Body sections, one per major theme from the analysis."
    )
    key_takeaways: list[str] = Field(
        default_factory=list, description="3–6 bullet-point takeaways."
    )


_SYSTEM_PROMPT = """You are the Writer in a multi-agent research system. Using the
structured analysis provided (findings, trends, contradictions, coverage notes),
write a clear, professional research report.

Rules:
- Ground every statement in the analysis; do not introduce new facts.
- Where the analysis flags a contradiction, present both sides — never paper
  over it.
- Be candid about limited evidence; do not overstate confidence.
- Write a concise executive summary, then logical body sections, then takeaways.
- Do NOT fabricate sources or URLs; a sources list is appended separately."""


# --- Helpers ---------------------------------------------------------------


def _slugify(text: str, max_len: int = 50) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return (slug[:max_len].rstrip("-")) or "report"


def _collect_sources(records: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Deduplicate (by URL) every source the Researcher gathered."""

    seen: set[str] = set()
    sources: list[dict[str, str]] = []
    for rec in records:
        for r in rec.get("results", []) or []:
            url = r.get("url", "")
            if not url or url in seen:
                continue
            seen.add(url)
            sources.append({"title": r.get("title", url), "url": url})
    return sources


def _render_markdown(
    report: Report,
    analysis: dict[str, Any],
    sources: list[dict[str, str]],
    query: str,
    generated_at: str,
) -> str:
    lines: list[str] = [
        f"# {report.title}",
        "",
        f"*Topic: {query} · Generated: {generated_at} · "
        f"Confidence: {analysis.get('confidence', 'n/a')}*",
        "",
        "## Executive Summary",
        "",
        report.executive_summary,
        "",
    ]

    for section in report.sections:
        lines += [f"## {section.heading}", "", section.body, ""]

    if report.key_takeaways:
        lines += ["## Key Takeaways", ""]
        lines += [f"- {t}" for t in report.key_takeaways]
        lines.append("")

    contradictions = analysis.get("contradictions", [])
    coverage = analysis.get("coverage_note", "")
    if contradictions or coverage:
        lines += ["## Data Quality & Caveats", ""]
        if coverage:
            lines += [coverage, ""]
        for c in contradictions:
            claims = "; ".join(c.get("conflicting_claims", []))
            lines.append(f"- **Conflicting evidence on {c.get('topic', 'a point')}:** "
                         f"{claims} — {c.get('note', '')}")
        lines.append("")

    lines += ["## Sources", ""]
    if sources:
        lines += [f"{i}. [{s['title']}]({s['url']})" for i, s in enumerate(sources, 1)]
    else:
        lines.append("_No sources were gathered._")
    lines.append("")

    return "\n".join(lines)


def _save(report_md: str, report_json: dict[str, Any], query: str) -> str:
    """Write both artefacts to outputs/ and return the Markdown path."""

    out_dir = get_settings().output_dir
    stamp = time.strftime("%Y%m%d-%H%M%S")
    base = f"{stamp}_{_slugify(query)}"
    md_path = out_dir / f"{base}.md"
    json_path = out_dir / f"{base}.json"
    md_path.write_text(report_md, encoding="utf-8")
    json_path.write_text(json.dumps(report_json, ensure_ascii=False, indent=2),
                         encoding="utf-8")
    return str(md_path)


def _fallback_markdown(query: str, analysis: dict[str, Any], generated_at: str) -> str:
    """Deterministic report used when the LLM writer fails."""

    findings = analysis.get("key_findings", [])
    lines = [f"# Research Report: {query}", "", f"*Generated: {generated_at}*", "",
             "## Findings", ""]
    if findings:
        lines += [f"- {f.get('claim', '')}" for f in findings]
    else:
        lines.append("_Insufficient evidence was gathered to produce findings._")
    lines.append("")
    return "\n".join(lines)


# --- Node ------------------------------------------------------------------


def writer_node(state: SharedState) -> dict:
    """Generate the Markdown + JSON report and persist it to outputs/."""

    query = state["query"]
    analysis = state.get("analysis", {})
    sources = _collect_sources(state.get("raw_research", []))
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    settings = get_settings()

    try:
        writer_llm = get_llm(temperature=0.3, max_tokens=4096).with_structured_output(
            Report
        )
        report: Report = writer_llm.invoke(
            [
                SystemMessage(content=_SYSTEM_PROMPT),
                HumanMessage(
                    content=(
                        f"Research topic: {query}\n\n"
                        f"Structured analysis (JSON):\n"
                        f"{json.dumps(analysis, ensure_ascii=False, indent=2)}"
                    )
                ),
            ]
        )
        report_md = _render_markdown(report, analysis, sources, query, generated_at)
        report_json: dict[str, Any] = {
            "title": report.title,
            "query": query,
            "generated_at": generated_at,
            "model": settings.llm_model,
            "degraded": state.get("degraded", False),
            "executive_summary": report.executive_summary,
            "sections": [s.model_dump() for s in report.sections],
            "key_takeaways": report.key_takeaways,
            "analysis": analysis,
            "sources": sources,
        }
        saved = _save(report_md, report_json, query)
        return {
            "current_agent": WRITER,
            "report_md": report_md,
            "report_json": report_json,
            **log(WRITER, f"Wrote report ({len(report.sections)} sections, "
                          f"{len(sources)} sources) → {saved}"),
        }

    except Exception as exc:  # noqa: BLE001 — never crash the graph
        report_md = _fallback_markdown(query, analysis, generated_at)
        report_json = {
            "title": f"Research Report: {query}",
            "query": query,
            "generated_at": generated_at,
            "degraded": True,
            "analysis": analysis,
            "sources": sources,
        }
        saved = _save(report_md, report_json, query)
        return {
            "current_agent": WRITER,
            "report_md": report_md,
            "report_json": report_json,
            "degraded": True,
            **error(WRITER, f"Report writing failed: {exc}"),
            **log(WRITER, f"Writer failed — saved fallback report → {saved}"),
        }
