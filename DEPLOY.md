# Deploying to Hugging Face Spaces

This app is ready for the **Streamlit** Space runtime. Configuration lives in the
YAML frontmatter at the top of `README.md` (HF reads it automatically). Secrets
are injected as environment variables, which `src/utils/config.py` already reads
— no code changes are needed.

## Prerequisites

- A Hugging Face account: https://huggingface.co/join
- An access token with **write** scope:
  https://huggingface.co/settings/tokens (create one, copy it)

## 1. Create the Space

Either via the website or the CLI.

**Website:** New → Space → choose **Streamlit** SDK → name it (e.g.
`autoresearch-agent`) → Create.

**CLI:**
```bash
pip install -U huggingface_hub
huggingface-cli login                       # paste your write token
huggingface-cli repo create autoresearch-agent --type space --space_sdk streamlit
```

## 2. Add your API keys as Space secrets

Space → **Settings → Variables and secrets → New secret**, add both:

| Name | Value |
|------|-------|
| `ANTHROPIC_API_KEY` | your Claude key |
| `TAVILY_API_KEY` | your Tavily key |

> Never commit `.env` — it's git-ignored. Keys live only in Space secrets.

## 3. Push the code

From the project root (replace `<USER>` and `<SPACE>`):

```bash
git remote add space https://huggingface.co/spaces/<USER>/<SPACE>
git push space main
```

When prompted for a password, paste your **HF write token** (not your account
password). Or embed it once:

```bash
git push https://<USER>:<HF_TOKEN>@huggingface.co/spaces/<USER>/<SPACE> main
```

## 4. Watch it build

The Space installs `requirements.txt` and launches `app.py` automatically. First
build takes a few minutes (LangGraph + LangChain wheels). Once green, your live
demo is at `https://huggingface.co/spaces/<USER>/<SPACE>`.

## Notes

- `outputs/` is ephemeral on Spaces (cleared on restart) — fine for a demo; the
  History panel shows reports generated in the current session.
- Free CPU tier is enough; runs take ~2–3 minutes per topic.
- To change the model, set an `LLM_MODEL` secret/variable (defaults to
  `claude-sonnet-4-6`).
