"""Tests for the report persistence helpers used by the UI (P7)."""

from __future__ import annotations

import json

from src.utils.config import get_settings
from src.utils.reports import list_reports, read_report


def test_list_and_read_roundtrip() -> None:
    out = get_settings().output_dir
    stem = "zzz_test_report_unique_123"
    md_path = out / f"{stem}.md"
    json_path = out / f"{stem}.json"
    md_path.write_text("# Test Report\n\nbody", encoding="utf-8")
    json_path.write_text(
        json.dumps({"title": "Test Report Title"}), encoding="utf-8"
    )
    try:
        refs = list_reports()
        ref = next((r for r in refs if r["stem"] == stem), None)
        assert ref is not None
        assert ref["title"] == "Test Report Title"
        assert ref["json_path"] is not None

        md, js = read_report(stem)
        assert md.startswith("# Test Report")
        assert js["title"] == "Test Report Title"
    finally:
        md_path.unlink(missing_ok=True)
        json_path.unlink(missing_ok=True)


if __name__ == "__main__":
    test_list_and_read_roundtrip()
    print("Reports helper test passed ✅")
