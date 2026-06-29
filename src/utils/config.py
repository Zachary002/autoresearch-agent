"""Centralised configuration.

All environment-driven settings live here so the rest of the codebase never
reads ``os.environ`` directly. This keeps secrets in one place and makes the
runtime behaviour easy to reason about and test.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

# Load `.env` once at import time. `override=False` means real environment
# variables (e.g. those injected by Hugging Face Spaces) win over the file.
load_dotenv(override=False)

# Project root = two levels up from this file (src/utils/config.py -> project).
PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    """Immutable view of all runtime configuration."""

    # LLM
    llm_provider: str
    llm_model: str
    anthropic_api_key: str | None

    # Tools
    tavily_api_key: str | None
    search_results_per_query: int

    # Orchestration
    max_retries: int

    # Output
    output_dir: Path

    @property
    def has_anthropic_key(self) -> bool:
        return bool(self.anthropic_api_key)

    @property
    def has_tavily_key(self) -> bool:
        return bool(self.tavily_api_key)


def _get_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the singleton settings object (cached for the process lifetime)."""

    output_dir = Path(os.getenv("OUTPUT_DIR", "outputs"))
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    return Settings(
        llm_provider=os.getenv("LLM_PROVIDER", "anthropic").lower(),
        llm_model=os.getenv("LLM_MODEL", "claude-sonnet-4-6"),
        anthropic_api_key=os.getenv("ANTHROPIC_API_KEY") or None,
        tavily_api_key=os.getenv("TAVILY_API_KEY") or None,
        search_results_per_query=_get_int("SEARCH_RESULTS_PER_QUERY", 5),
        max_retries=_get_int("MAX_RETRIES", 2),
        output_dir=output_dir,
    )
