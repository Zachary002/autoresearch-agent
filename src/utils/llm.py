"""LLM provider abstraction.

Every agent obtains its model through :func:`get_llm`. Routing the whole system
through a single factory means we can swap the underlying provider or model from
one place (config / env) without touching agent code — a deliberate design
choice for a portfolio project that wants to show clean architecture rather than
hard-wired ``ChatAnthropic(...)`` calls scattered everywhere.

Default provider: Anthropic Claude (``claude-sonnet-4-6``).
"""

from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel

from .config import get_settings


class LLMConfigError(RuntimeError):
    """Raised when the requested LLM provider cannot be constructed."""


def get_llm(
    *,
    model: str | None = None,
    temperature: float = 0.0,
    max_tokens: int = 4096,
) -> BaseChatModel:
    """Build a chat model for the configured provider.

    Args:
        model: Override the configured model id (defaults to ``LLM_MODEL``).
        temperature: Sampling temperature. Agents that must be deterministic
            (planning, routing) use ``0.0``; the writer may raise it.
        max_tokens: Upper bound on generated tokens for a single call.

    Returns:
        A LangChain ``BaseChatModel`` ready to use in a LangGraph node.

    Raises:
        LLMConfigError: If the provider is unknown or its API key is missing.
    """

    settings = get_settings()
    provider = settings.llm_provider
    model_id = model or settings.llm_model

    if provider == "anthropic":
        return _build_anthropic(model_id, temperature, max_tokens)

    raise LLMConfigError(
        f"Unsupported LLM_PROVIDER={provider!r}. Supported providers: 'anthropic'."
    )


def _build_anthropic(
    model_id: str, temperature: float, max_tokens: int
) -> BaseChatModel:
    settings = get_settings()
    if not settings.has_anthropic_key:
        raise LLMConfigError(
            "ANTHROPIC_API_KEY is not set. Add it to your .env "
            "(see .env.example) before running agents that call Claude."
        )

    # Imported lazily so the rest of the package (config, state) can be used in
    # environments where langchain-anthropic isn't installed yet.
    from langchain_anthropic import ChatAnthropic

    return ChatAnthropic(
        model=model_id,
        temperature=temperature,
        max_tokens=max_tokens,
        api_key=settings.anthropic_api_key,
        timeout=60,
        max_retries=2,
    )
