---
title: AutoResearch Agent
emoji: 🔎
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# AutoResearch Agent 🔎🤖

> Multi-agent market-research & report-generation system built on **LangGraph**.
> Give it a topic — *"State of AI-startup funding in the UK, 2026"* — and a team
> of specialised agents plans the work, searches the web, cross-checks the
> findings, and writes a structured report (Markdown + JSON).

This is a portfolio project for **AI Engineer / Data Scientist** roles. The goal
is to demonstrate *system design*: a `StateGraph` of cooperating agents with a
Supervisor that controls flow, gates quality, and degrades gracefully on
failure — not a thin wrapper around a single LLM call.

**🔗 Live demo:** https://huggingface.co/spaces/zacharyzhang1002/autoresearch-agent

---

## ✨ Highlights

- **4 specialised agents** + a **Supervisor / Router** wired with LangGraph's
  `StateGraph`.
- **Parallel research** via LangGraph's `Send` API (fan-out / fan-in).
- **Quality gating with bounded retries** — the Supervisor can send an agent
  back for rework (max 2) and degrades gracefully instead of crashing.
- **Pluggable LLM** — Claude (`claude-sonnet-4-6`) by default, swappable from
  config via a single `get_llm()` factory.
- **Live reasoning UI** (Streamlit) showing which agent is working and why.
- **Evaluation harness** producing the metrics quoted below.

## 🏗️ Architecture

```mermaid
graph TD
    START([User Query]) --> Planner[🧭 Planner]
    Planner --> SUP{🎯 Supervisor / Router}
    SUP -->|dispatch subtasks| RES[🔍 Researcher  ·  parallel]
    RES -->|info not enough| RES
    RES --> SUP
    SUP -->|research OK| ANA[📊 Analyst]
    ANA --> SUP
    SUP -->|analysis OK| WRI[✍️ Writer]
    WRI --> SUP
    SUP -->|quality fail & retry<2| RES
    SUP -->|search failed → degrade| WRI
    SUP -->|report OK| END([📄 Report .md + .json])
```

| Agent | Role |
|-------|------|
| **Planner** | Decomposes the topic into 3–5 structured subtasks. |
| **Researcher** | Runs Tavily search per subtask in a ReAct loop; dedups & filters. Fans out in parallel. |
| **Analyst** | Extracts key data points, cross-validates, flags contradictions instead of guessing. |
| **Writer** | Produces the final report: Executive Summary + sections + sources, plus a JSON version. |
| **Supervisor** | Controls the flow, gates output quality, retries (≤2), and degrades gracefully. |

## 📁 Project structure

```
.
├── src/
│   ├── agents/        # planner / researcher / analyst / writer
│   ├── graph/         # state.py (SharedState + reducers) + workflow.py (StateGraph + Supervisor)
│   ├── tools/         # Tavily search wrapper
│   └── utils/         # config.py, llm.py (provider abstraction), reports.py
├── outputs/           # generated reports (.md + .json)
├── tests/             # unit + integration tests, evaluation.py harness
├── app.py             # Streamlit entry point
├── requirements.txt
└── README.md
```

## 🚀 Getting started

```bash
# 1. Install
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Configure
cp .env.example .env
#   then add ANTHROPIC_API_KEY and TAVILY_API_KEY

# 3. Run the UI
streamlit run app.py
```

## 🔧 Configuration

All settings are environment-driven (see `.env.example`). The model is changed in
one place — `LLM_MODEL` — and the entire system follows.

## 📊 Evaluation

Measured by `tests/evaluation.py`, which runs the full pipeline end-to-end over a
set of research topics and records completion, latency, evidence volume, and
rework.

```bash
PYTHONPATH=. python tests/evaluation.py --limit 10   # or a smaller --limit
```

Results below are from a 3-topic validation run (UK AI funding · Norway EV
adoption · global semiconductor supply chain):

| Metric | Value |
|--------|-------|
| Topics evaluated | 3 |
| Task completion rate | 100% |
| Avg. report generation time | 147 s |
| Avg. sources per report | 40 |
| Avg. findings per report | 16 |
| Avg. agent retries per run | 0.0 |

> Retries stay at 0 when web search returns solid evidence (the quality gate
> passes on the first attempt). The retry → graceful-degradation path is
> exercised directly in `tests/test_retry_integration.py`.

## 🧪 Testing

```bash
python -m pytest            # full suite (live tests run only if API keys are set)
```

Unit/logic tests (Supervisor routing, reducers, retry loop) run without API
keys; per-agent and full-pipeline tests are key-gated and skip cleanly without
them.

## 🛣️ Status

**Complete (P0–P9).** Multi-agent backend, Supervisor quality gating, Streamlit
UI, evaluation harness, and Hugging Face Spaces deployment are all built,
verified, and live. See `DEPLOY.md` for the deployment setup.

## 📝 License

MIT
