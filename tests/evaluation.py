"""Evaluation harness — benchmarks the full pipeline across research topics.

Runs each topic end-to-end and records four metrics:
- **task completion rate** — share of runs that produced a non-degraded report
  with at least one extracted finding;
- **average report generation time** (seconds);
- **average sources per report** (unique URLs gathered);
- **agent retry rate** — average Supervisor-triggered reworks per run.

Usage:
    python tests/evaluation.py            # all topics
    python tests/evaluation.py --limit 3  # first 3 topics (cheaper smoke run)

Results are printed as a Markdown table and saved to
``outputs/evaluation_results.json``.
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Any

from src.graph.state import initial_state
from src.graph.workflow import build_graph

TOPICS = [
    "State of UK AI-startup funding, 2026",
    "Electric vehicle adoption trends in Norway, 2026",
    "Global semiconductor supply-chain status, 2026",
    "Plant-based meat market growth and challenges, 2026",
    "Remote work adoption in the tech industry, 2026",
    "Quantum computing commercialization progress, 2026",
    "Renewable energy investment in Southeast Asia, 2026",
    "Generative AI regulation landscape in the EU, 2026",
    "Creator economy monetization trends, 2026",
    "Lab-grown diamond market disruption, 2026",
]


def _unique_sources(final: dict[str, Any]) -> int:
    urls: set[str] = set()
    for rec in final.get("raw_research", []):
        for r in rec.get("results", []) or []:
            if r.get("url"):
                urls.add(r["url"])
    return len(urls)


def evaluate_topic(graph, topic: str) -> dict[str, Any]:
    start = time.time()
    final = graph.invoke(initial_state(topic), config={"recursion_limit": 30})
    elapsed = time.time() - start

    analysis = final.get("analysis", {}) or {}
    findings = len(analysis.get("key_findings", []))
    degraded = bool(final.get("degraded", False))
    retries = sum((final.get("retry_count", {}) or {}).values())
    completed = bool(final.get("report_md")) and findings >= 1 and not degraded

    return {
        "topic": topic,
        "completed": completed,
        "degraded": degraded,
        "time_s": round(elapsed, 1),
        "sources": _unique_sources(final),
        "findings": findings,
        "retries": retries,
        "subtasks": len(final.get("plan", [])),
    }


def aggregate(results: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(results)
    if n == 0:
        return {}
    completed = sum(1 for r in results if r["completed"])
    return {
        "runs": n,
        "completion_rate": round(100 * completed / n, 1),
        "avg_time_s": round(sum(r["time_s"] for r in results) / n, 1),
        "avg_sources": round(sum(r["sources"] for r in results) / n, 1),
        "avg_findings": round(sum(r["findings"] for r in results) / n, 1),
        "avg_retries": round(sum(r["retries"] for r in results) / n, 2),
    }


def _markdown_table(summary: dict[str, Any]) -> str:
    return (
        "| Metric | Value |\n"
        "|--------|-------|\n"
        f"| Topics evaluated | {summary['runs']} |\n"
        f"| Task completion rate | {summary['completion_rate']}% |\n"
        f"| Avg. report generation time | {summary['avg_time_s']} s |\n"
        f"| Avg. sources per report | {summary['avg_sources']} |\n"
        f"| Avg. findings per report | {summary['avg_findings']} |\n"
        f"| Avg. agent retries per run | {summary['avg_retries']} |\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="AutoResearch evaluation harness")
    parser.add_argument("--limit", type=int, default=len(TOPICS),
                        help="Evaluate only the first N topics.")
    args = parser.parse_args()

    from src.utils.config import get_settings

    topics = TOPICS[: args.limit]
    graph = build_graph()
    results: list[dict[str, Any]] = []

    for i, topic in enumerate(topics, 1):
        print(f"[{i}/{len(topics)}] {topic} …", flush=True)
        try:
            res = evaluate_topic(graph, topic)
        except Exception as exc:  # noqa: BLE001 — record failures, keep going
            res = {"topic": topic, "completed": False, "degraded": True,
                   "time_s": 0, "sources": 0, "findings": 0, "retries": 0,
                   "error": f"{type(exc).__name__}: {exc}"}
        results.append(res)
        print(f"    -> completed={res['completed']} time={res['time_s']}s "
              f"sources={res['sources']} findings={res['findings']} "
              f"retries={res['retries']}", flush=True)

    summary = aggregate(results)
    out = get_settings().output_dir / "evaluation_results.json"
    out.write_text(
        json.dumps({"summary": summary, "results": results}, ensure_ascii=False,
                   indent=2),
        encoding="utf-8",
    )

    print("\n=== SUMMARY ===")
    print(_markdown_table(summary))
    print(f"Saved full results → {out}")


if __name__ == "__main__":
    main()
