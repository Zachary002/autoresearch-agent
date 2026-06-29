# Deploying to Hugging Face Spaces

**Live:** https://huggingface.co/spaces/zacharyzhang1002/autoresearch-agent

This app is deployed as a **Docker** Space (HF's create API currently accepts
`gradio | docker | static` as the SDK; Docker gives full control over the
Streamlit runtime). Configuration lives in the YAML frontmatter at the top of
`README.md` (`sdk: docker`, `app_port: 7860`) and the `Dockerfile`. Secrets are
injected as environment variables, which `src/utils/config.py` already reads —
no code changes needed.

## How it was deployed

1. **Frontmatter + Dockerfile** — `README.md` declares `sdk: docker` /
   `app_port: 7860`; the `Dockerfile` installs `requirements.txt` and runs
   `streamlit run app.py --server.port=7860 --server.address=0.0.0.0` as a
   non-root user.

2. **Create the Space** (Docker SDK):
   ```python
   from huggingface_hub import create_repo
   create_repo("zacharyzhang1002/autoresearch-agent",
               repo_type="space", space_sdk="docker", exist_ok=True)
   ```

3. **Set secrets** (so the app can call Claude + Tavily):
   ```python
   from huggingface_hub import add_space_secret
   add_space_secret("zacharyzhang1002/autoresearch-agent", "ANTHROPIC_API_KEY", "…")
   add_space_secret("zacharyzhang1002/autoresearch-agent", "TAVILY_API_KEY", "…")
   ```
   Or via the website: Space → Settings → Variables and secrets.

4. **Push the code:**
   ```bash
   git remote add space https://huggingface.co/spaces/zacharyzhang1002/autoresearch-agent
   git push space main          # auth with an HF *write* token when prompted
   ```

## Updating the deployment

Commit changes locally, then `git push space main` again. The Space rebuilds the
Docker image and relaunches automatically.

## Notes

- `.env` is git-ignored — keys live only in Space secrets, never in the repo.
- `outputs/` is ephemeral on Spaces (cleared on restart) — fine for a demo; the
  History panel shows reports generated in the current session.
- Free `cpu-basic` hardware is enough; runs take ~2–3 minutes per topic.
- To change the model, set an `LLM_MODEL` secret/variable (defaults to
  `claude-sonnet-4-6`).
