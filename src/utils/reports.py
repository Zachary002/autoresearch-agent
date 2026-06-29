"""Report persistence helpers (UI-agnostic).

Pure functions for listing and reading the reports the Writer saved to
``outputs/``. Kept free of any Streamlit imports so they can be unit-tested and
reused outside the UI.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, TypedDict

from .config import get_settings


class ReportRef(TypedDict):
    stem: str  # filename without extension (shared by the .md and .json pair)
    title: str
    md_path: Path
    json_path: Path | None
    mtime: float


def list_reports() -> list[ReportRef]:
    """Return saved reports, newest first."""

    out = get_settings().output_dir
    refs: list[ReportRef] = []
    for md in sorted(out.glob("*.md"), key=lambda p: p.stat().st_mtime, reverse=True):
        js = md.with_suffix(".json")
        title = md.stem
        if js.exists():
            try:
                title = json.loads(js.read_text(encoding="utf-8")).get("title", md.stem)
            except (json.JSONDecodeError, OSError):
                pass
        refs.append(
            ReportRef(
                stem=md.stem,
                title=title,
                md_path=md,
                json_path=js if js.exists() else None,
                mtime=md.stat().st_mtime,
            )
        )
    return refs


def read_report(stem: str) -> tuple[str, dict[str, Any]]:
    """Return (markdown, json_dict) for a saved report by its filename stem."""

    out = get_settings().output_dir
    md = out / f"{stem}.md"
    js = out / f"{stem}.json"
    md_text = md.read_text(encoding="utf-8") if md.exists() else ""
    js_data: dict[str, Any] = {}
    if js.exists():
        try:
            js_data = json.loads(js.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            js_data = {}
    return md_text, js_data
