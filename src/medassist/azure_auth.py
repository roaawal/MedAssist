"""Shared Azure credentials.

Each Azure service uses its key when one is configured; otherwise Microsoft Entra ID via
DefaultAzureCredential (managed identity in Azure, `az login` / VS Code sign-in on a developer machine).
Managed identity is the recommended setup for production: no secrets in configuration.
"""
from __future__ import annotations

from functools import lru_cache

from medassist.config import get_settings

COGNITIVE_SCOPE = "https://cognitiveservices.azure.com/.default"


@lru_cache
def entra_credential():
    from azure.identity import DefaultAzureCredential

    client_id = get_settings().azure_client_id or None
    return DefaultAzureCredential(managed_identity_client_id=client_id)


def key_or_entra(key: str):
    """AzureKeyCredential when a key is set, else the Entra ID credential."""
    if key:
        from azure.core.credentials import AzureKeyCredential

        return AzureKeyCredential(key)
    return entra_credential()


@lru_cache
def openai_token_provider():
    from azure.identity import get_bearer_token_provider

    return get_bearer_token_provider(entra_credential(), COGNITIVE_SCOPE)
