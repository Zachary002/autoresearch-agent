"""Web search tool (Tavily).

A thin, normalised wrapper around the Tavily API. The rest of the system depends
only on :func:`search` and the :class:`SearchError` it raises — so swapping the
search backend later touches just this file. Hard failures raise ``SearchError``;
the Researcher catches it and degrades gracefully (never crashes the graph).
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, TypedDict

from ..utils.config import get_settings


class SearchError(RuntimeError):
    """Raised when a search cannot be completed (missing key, API failure)."""


class SearchResult(TypedDict):
    title: str
    url: str
    content: str  # snippet / extracted content
    score: float


@lru_cache(maxsize=1)
def _client():
    """Construct the Tavily client once (cached for the process)."""

    settings = get_settings()
    if not settings.has_tavily_key:
        raise SearchError(
            "TAVILY_API_KEY is not set. Add it to your .env (see .env.example)."
        )
    from tavily import TavilyClient  # imported lazily

    return TavilyClient(api_key=settings.tavily_api_key)


def _normalise(raw: dict[str, Any]) -> SearchResult:
    return SearchResult(
        title=(raw.get("title") or "").strip(),
        url=(raw.get("url") or "").strip(),
        content=(raw.get("content") or "").strip(),
        score=float(raw.get("score") or 0.0),
    )


def search(query: str, max_results: int | None = None) -> list[SearchResult]:
    """Run one web search and return normalised, de-duplicated results.

    Args:
        query: The search query.
        max_results: Results to request (defaults to ``SEARCH_RESULTS_PER_QUERY``).

    Returns:
        A list of unique :class:`SearchResult` (deduplicated by URL).

    Raises:
        SearchError: If the key is missing or the API call fails.
    """

    settings = get_settings()
    k = max_results or settings.search_results_per_query

    try:
        response = _client().search(
            query=query,
            max_results=k,
            search_depth="basic",
        )
    except SearchError:
        raise
    except Exception as exc:  # noqa: BLE001 — surface as a domain error
        raise SearchError(f"Tavily search failed: {type(exc).__name__}: {exc}") from exc

    seen: set[str] = set()
    results: list[SearchResult] = []
    for raw in response.get("results", []):
        item = _normalise(raw)
        if not item["url"] or item["url"] in seen:
            continue
        seen.add(item["url"])
        results.append(item)
    return results
