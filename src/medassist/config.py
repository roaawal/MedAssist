"""Central configuration, loaded from environment / .env."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=PROJECT_ROOT / ".env", extra="ignore")

    # Database (SQLite fallback keeps the prototype runnable without Postgres)
    database_url: str = f"sqlite:///{(PROJECT_ROOT / 'medassist.db').as_posix()}"

    # LLM
    llm_provider: Literal["azure_openai", "openai", "anthropic"] = "azure_openai"
    llm_temperature: float = 0.2

    azure_openai_endpoint: str = ""
    azure_openai_api_key: str = ""
    azure_openai_api_version: str = "2024-10-21"
    azure_openai_chat_deployment: str = "gpt-5"  # strong model for images and complex clinical tasks
    azure_openai_fast_deployment: str = "gpt-4.1-mini"  # default for routine chat, routing, verification and memory
    azure_openai_embedding_deployment: str = "text-embedding-3-large"

    openai_api_key: str = ""
    openai_chat_model: str = "gpt-4o"
    openai_embedding_model: str = "text-embedding-3-large"

    anthropic_api_key: str = ""
    anthropic_chat_model: str = "claude-sonnet-5-5"

    # Azure authentication: when a service's key / connection string is empty, the app signs in with
    # Microsoft Entra ID (DefaultAzureCredential → managed identity on Azure, `az login` locally).
    azure_use_entra_id: bool = False
    azure_client_id: str = ""  # user-assigned managed identity (optional)

    # Vector store
    vector_backend: Literal["chroma", "azure_search"] = "chroma"
    chroma_persist_dir: str = str(PROJECT_ROOT / ".chroma")
    azure_search_endpoint: str = ""           # https://<name>.search.windows.net
    azure_search_key: str = ""                # admin key (empty → Entra ID)
    azure_search_index_prefix: str = "medassist"
    azure_search_semantic_ranker: bool = True  # needs Basic tier or higher with semantic ranker enabled
    azure_maps_subscription_key: str = ""     # server-side key for geocoding and nearby-place search
    knowledge_dir: str = str(PROJECT_ROOT / "data" / "knowledge")

    # Storage
    storage_backend: Literal["local", "azure_blob"] = "local"
    local_upload_dir: str = str(PROJECT_ROOT / ".uploads")
    azure_storage_connection_string: str = ""  # or leave empty and set the account URL (Entra ID)
    azure_storage_account_url: str = ""        # https://<account>.blob.core.windows.net
    azure_blob_container: str = "patient-documents"
    azure_blob_kb_container: str = "knowledge-sources"  # preserved originals of crawled sources

    # Azure AI Document Intelligence (OCR + layout for uploads and knowledge PDFs)
    azure_docintel_endpoint: str = ""          # https://<name>.cognitiveservices.azure.com/
    azure_docintel_key: str = ""
    azure_docintel_model: str = "prebuilt-layout"
    docintel_for_kb_pdfs: bool = True          # also use it for guideline PDFs (better headings/tables)
    docintel_key_value_pairs: bool = False     # add-on: "Patient name: …", "Date: …" fields from uploads (may cost extra)

    # Azure Application Insights (app telemetry; never contains message text or patient identifiers)
    applicationinsights_connection_string: str = ""
    otel_service_name: str = "medassist"

    # Web search
    tavily_api_key: str = ""

    # Langfuse
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"
    # Off: traces keep timings, token counts, models and scores, but prompts and answers are replaced by
    # "[redacted]" before they leave the app. Turn on only for test accounts or synthetic eval runs.
    langfuse_capture_content: bool = False

    # Trust: check every cited sentence against its source with one extra model call per answer
    claim_check_enabled: bool = True
    claim_revise_enabled: bool = False  # keep one-pass claim verification; avoid a second check/rewrite cycle

    # Chat behaviour
    session_history_turns: int = 12
    long_term_memory_items: int = 15
    # The memory model call runs after the answer is shown, so the patient does not wait for it. Off: it runs
    # before the answer appears (tests turn it off so they can read memory right after a turn).
    memory_in_background: bool = True
    retrieval_k: int = 5
    # Ranked results taken from the search before the final pick (at most 2 chunks per page, near-duplicates folded).
    # 0 = twice retrieval_k. With only 10, half the searches (74 of 150 on the test set, 2026-11-21) ended with fewer
    # than 5 sources, because one page's extra chunks were dropped and nothing was left to fill the slot; with 50
    # it was 9 of 150, the right page's rank unchanged (measured with plain hybrid search, semantic ranker off). It is
    # one search either way, no extra model call; Azure only sends back more chunk text.
    retrieval_candidates: int = 50
    retrieval_dedup: bool = False              # fold the same fact from different sites into one cited chunk
    retrieval_dedup_threshold: float = 0.90   # embedding cosine; raise if distinct facts get merged

    # Per-patient answer cache: the same patient asking the same (or a very similar) question again gets the earlier
    # answer without a new search and generation. Safety checks and routing still run on every message.
    answer_cache_enabled: bool = True
    answer_cache_threshold: float = 0.93      # embedding cosine between the two search queries
    answer_cache_ttl_days: int = 7
    answer_cache_max_per_patient: int = 200

    # The answer model also lists the medical terms it used with a short meaning, shown on hover in the chat
    # (glossary_markup.py). Off: only terms in data/glossary.json are explained.
    term_explain_enabled: bool = True

    # Knowledge-base ingestion
    kb_auto_approve_public_domain: bool = True   # 'ingest' sources go live without manual review
    kb_crawl_delay_s: float = 2.0                # per-host politeness delay

    @property
    def langfuse_enabled(self) -> bool:
        return bool(self.langfuse_public_key and self.langfuse_secret_key)

    @property
    def web_search_enabled(self) -> bool:
        return bool(self.tavily_api_key)

    @property
    def azure_openai_enabled(self) -> bool:
        return bool(self.azure_openai_endpoint and (self.azure_openai_api_key or self.azure_use_entra_id))

    @property
    def docintel_enabled(self) -> bool:
        return bool(self.azure_docintel_endpoint and (self.azure_docintel_key or self.azure_use_entra_id))

    @property
    def appinsights_enabled(self) -> bool:
        return bool(self.applicationinsights_connection_string)


@lru_cache
def get_settings() -> Settings:
    return Settings()
