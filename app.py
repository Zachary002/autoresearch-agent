"""Streamlit UI for AutoResearch Agent.

Layout:
- Left: topic input + history of past reports (read from outputs/).
- Right: live agent activity stream while a run is in progress.
- Bottom: report preview + Markdown / JSON download buttons.

The live stream is driven by LangGraph's ``.stream(stream_mode="values")``,
which yields the full shared state after each node — so the reasoning log and
the active agent update in real time as Planner → Researcher(s) → Analyst →
Writer execute under the Supervisor.
"""

from __future__ import annotations

import json

import streamlit as st

from src.graph.state import initial_state
from src.graph.workflow import build_graph
from src.utils.config import get_settings
from src.utils.reports import list_reports, read_report

AGENT_ICONS = {
    "planner": "🧭",
    "researcher": "🔍",
    "analyst": "📊",
    "writer": "✍️",
    "supervisor": "🎯",
}


@st.cache_resource
def get_graph():
    """Compile the graph once per server process."""

    return build_graph()


def _render_logs(container, logs: list[dict], current: str) -> None:
    """(Re)render the reasoning stream inside a placeholder container."""

    with container.container():
        if current:
            icon = AGENT_ICONS.get(current, "•")
            st.caption(f"Active: {icon} {current}")
        for entry in logs:
            icon = AGENT_ICONS.get(entry["agent"], "•")
            st.markdown(f"{icon} **{entry['agent']}** — {entry['message']}")


def _run(query: str, right_col) -> dict:
    """Stream a run, updating the right column live; return the final state."""

    graph = get_graph()
    final: dict = {}
    with right_col:
        st.subheader("Agent activity")
        placeholder = st.empty()
        with st.spinner("Agents working… this can take ~1 minute"):
            for state in graph.stream(
                initial_state(query),
                stream_mode="values",
                config={"recursion_limit": 30},
            ):
                final = state
                _render_logs(
                    placeholder, state.get("logs", []), state.get("current_agent", "")
                )
    return final


def _show_report(md: str, js: dict, *, degraded: bool, errors: list) -> None:
    """Render the report preview, status banners, and download buttons."""

    st.divider()
    st.subheader("📄 Report")

    if degraded:
        st.warning(
            "This run was **degraded** — one or more stages fell back after "
            "exhausting retries. Findings may be thinner than usual."
        )
    if errors:
        with st.expander(f"⚠️ {len(errors)} recoverable error(s)"):
            for e in errors:
                st.write(f"- **{e.get('agent')}**: {e.get('error')}")

    stem = js.get("_stem") or "report"
    c1, c2 = st.columns(2)
    with c1:
        st.download_button(
            "⬇️ Markdown",
            data=md,
            file_name=f"{stem}.md",
            mime="text/markdown",
            use_container_width=True,
        )
    with c2:
        st.download_button(
            "⬇️ JSON",
            data=json.dumps(js, ensure_ascii=False, indent=2),
            file_name=f"{stem}.json",
            mime="application/json",
            use_container_width=True,
        )

    st.markdown(md)


def main() -> None:
    st.set_page_config(page_title="AutoResearch Agent", page_icon="🔎", layout="wide")
    st.title("🔎 AutoResearch Agent")
    st.caption("Multi-agent market research & report generation — built on LangGraph")

    settings = get_settings()
    if not settings.has_anthropic_key:
        st.error("ANTHROPIC_API_KEY is not set. Add it to your .env to run research.")
    if not settings.has_tavily_key:
        st.warning("TAVILY_API_KEY is not set — research will degrade without web search.")

    left, right = st.columns([1, 2], gap="large")

    with left:
        st.subheader("New research")
        query = st.text_area(
            "Research topic",
            placeholder="e.g. State of UK AI-startup funding, 2026",
            height=90,
        )
        run = st.button(
            "🚀 Run research",
            type="primary",
            use_container_width=True,
            disabled=not settings.has_anthropic_key,
        )

        st.subheader("History")
        reports = list_reports()
        if reports:
            labels = {r["stem"]: r["title"] for r in reports}
            selected = st.radio(
                "Past reports",
                options=[r["stem"] for r in reports],
                format_func=lambda s: labels[s],
                label_visibility="collapsed",
            )
        else:
            selected = None
            st.caption("No reports yet — run one above.")

    # --- Run a new research job ---
    if run and query.strip():
        final = _run(query.strip(), right)
        js = dict(final.get("report_json", {}))
        st.session_state["last"] = {
            "md": final.get("report_md", ""),
            "js": js,
            "degraded": final.get("degraded", False),
            "errors": final.get("errors", []),
        }
        st.session_state["view"] = "last"

    # --- Decide what to show at the bottom ---
    view = st.session_state.get("view")
    if view == "last" and "last" in st.session_state:
        data = st.session_state["last"]
        _show_report(
            data["md"], data["js"], degraded=data["degraded"], errors=data["errors"]
        )
    elif selected:
        md, js = read_report(selected)
        js = {**js, "_stem": selected}
        _show_report(md, js, degraded=js.get("degraded", False), errors=[])


if __name__ == "__main__":
    main()
else:
    # Streamlit executes the module body without setting __main__.
    main()
