"""LLM and embedding factories (Azure OpenAI)."""
from __future__ import annotations

from functools import lru_cache

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel

from medassist.config import get_settings


def _azure_auth_kwargs() -> dict:
    """API key if configured, otherwise an Entra ID token provider (managed identity)."""
    s = get_settings()
    if s.azure_openai_api_key:
        return {"api_key": s.azure_openai_api_key}
    from medassist.azure_auth import openai_token_provider

    return {"azure_ad_token_provider": openai_token_provider()}


@lru_cache
def get_chat_model(temperature: float | None = None, fast: bool = True, deployment: str | None = None) -> BaseChatModel:
    """The fast or the strong chat deployment, or a named one (used by the evaluation's judge)."""
    s = get_settings()
    temp = s.llm_temperature if temperature is None else temperature
    from langchain_openai import AzureChatOpenAI

    deployment = deployment or (s.azure_openai_fast_deployment if fast else s.azure_openai_chat_deployment)
    # Azure GPT-5 reasoning deployments do not accept the temperature parameter.
    is_gpt5 = deployment.lower().startswith("gpt-5")
    extra_generation = {"max_completion_tokens": 4096, "reasoning_effort": "low"} if is_gpt5 else {}
    return AzureChatOpenAI(
        azure_endpoint=s.azure_openai_endpoint,
        api_version=s.azure_openai_api_version,
        azure_deployment=deployment,
        temperature=None if is_gpt5 else temp,
        max_retries=3,
        **extra_generation,
        **_azure_auth_kwargs(),
    )


@lru_cache
def get_embeddings() -> Embeddings:
    """Multilingual embeddings (text-embedding-3-large handles Arabic well)."""
    s = get_settings()
    if not s.azure_openai_enabled:
        raise RuntimeError(
            "No embedding provider configured: set AZURE_OPENAI_ENDPOINT + AZURE_OPENAI_API_KEY "
            "(or AZURE_USE_ENTRA_ID=true)."
        )
    from langchain_openai import AzureOpenAIEmbeddings

    return AzureOpenAIEmbeddings(
        azure_endpoint=s.azure_openai_endpoint,
        api_version=s.azure_openai_api_version,
        azure_deployment=s.azure_openai_embedding_deployment,
        max_retries=3,
        **_azure_auth_kwargs(),
    )
