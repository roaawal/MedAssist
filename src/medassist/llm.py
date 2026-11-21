"""LLM and embedding factories (Azure OpenAI default; OpenAI and Anthropic supported)."""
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
def get_chat_model(temperature: float | None = None, fast: bool = True) -> BaseChatModel:
    s = get_settings()
    temp = s.llm_temperature if temperature is None else temperature
    if s.llm_provider == "azure_openai":
        from langchain_openai import AzureChatOpenAI

        deployment = s.azure_openai_fast_deployment if fast else s.azure_openai_chat_deployment
        # Azure GPT-5 reasoning deployments do not accept the temperature parameter.
        is_gpt5 = deployment.lower().startswith("gpt-5")
        azure_temperature = None if is_gpt5 else temp
        extra_generation = {"max_completion_tokens": 4096, "reasoning_effort": "low"} if is_gpt5 else {}
        return AzureChatOpenAI(
            azure_endpoint=s.azure_openai_endpoint,
            api_version=s.azure_openai_api_version,
            azure_deployment=deployment,
            temperature=azure_temperature,
            max_retries=3,
            **extra_generation,
            **_azure_auth_kwargs(),
        )
    if s.llm_provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=s.openai_chat_model, api_key=s.openai_api_key, temperature=temp)
    if s.llm_provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(model=s.anthropic_chat_model, api_key=s.anthropic_api_key, temperature=temp,
                             max_tokens=2048)
    raise ValueError(f"Unknown LLM_PROVIDER: {s.llm_provider}")


@lru_cache
def get_embeddings() -> Embeddings:
    """Multilingual embeddings (text-embedding-3-large handles Arabic well).

    Anthropic has no embeddings endpoint, so embeddings always come from Azure OpenAI / OpenAI.
    """
    s = get_settings()
    if s.azure_openai_enabled:
        from langchain_openai import AzureOpenAIEmbeddings

        return AzureOpenAIEmbeddings(
            azure_endpoint=s.azure_openai_endpoint,
            api_version=s.azure_openai_api_version,
            azure_deployment=s.azure_openai_embedding_deployment,
            max_retries=3,
            **_azure_auth_kwargs(),
        )
    if s.openai_api_key:
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(model=s.openai_embedding_model, api_key=s.openai_api_key)
    raise RuntimeError(
        "No embedding provider configured: set AZURE_OPENAI_ENDPOINT + AZURE_OPENAI_API_KEY "
        "(or AZURE_USE_ENTRA_ID=true), or OPENAI_API_KEY."
    )
