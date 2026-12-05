"""Check .env: which services are configured, and (with --ping) whether each one actually answers.

    python scripts/check_env.py          # settings only, no network
    python scripts/check_env.py --ping   # also connect to the database and every Azure service (tiny, ~free calls)

Never prints keys or connection strings.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medassist.config import get_settings  # noqa: E402

OK, WARN, FAIL, OFF = "OK  ", "WARN", "FAIL", "off "
problems = 0


def line(status: str, name: str, msg: str = "") -> None:
    global problems
    problems += status == FAIL
    print(f"[{status}] {name:<26} {msg}")


def placeholder(v: str) -> bool:
    return "<your" in v or "<account>" in v


def static_checks(s) -> None:
    print("Settings")
    if s.azure_sql_server:
        if placeholder(s.azure_sql_server):
            line(FAIL, "Database", "AZURE_SQL_SERVER still a placeholder")
        elif not (s.azure_sql_database and s.azure_sql_user and s.azure_sql_password):
            line(FAIL, "Database", "Azure SQL: AZURE_SQL_DATABASE, AZURE_SQL_USER or AZURE_SQL_PASSWORD is empty")
        else:
            line(OK, "Database", f"Azure SQL ({s.azure_sql_server}/{s.azure_sql_database})")
    else:
        db = s.database_url
        line(OK, "Database", "Postgres" if db.startswith("postgresql") else "SQLite (local file)")

    if placeholder(s.azure_openai_endpoint) or not s.azure_openai_endpoint:
        line(FAIL, "Azure OpenAI", "AZURE_OPENAI_ENDPOINT still a placeholder")
    elif not (s.azure_openai_api_key or s.azure_use_entra_id):
        line(FAIL, "Azure OpenAI", "AZURE_OPENAI_API_KEY is empty")
    else:
        line(OK, "Azure OpenAI", f"chat={s.azure_openai_chat_deployment}  embeddings={s.azure_openai_embedding_deployment}")

    if s.vector_backend == "azure_search":
        if placeholder(s.azure_search_endpoint) or not s.azure_search_endpoint:
            line(FAIL, "AI Search", "AZURE_SEARCH_ENDPOINT still a placeholder")
        elif not (s.azure_search_key or s.azure_use_entra_id):
            line(FAIL, "AI Search", "AZURE_SEARCH_KEY is empty")
        else:
            line(OK, "AI Search", f"indexes {s.azure_search_index_prefix}-ra-kb / -general-kb, "
                                  f"semantic ranker {'on' if s.azure_search_semantic_ranker else 'off'}")
    else:
        line(OFF, "AI Search", "using local Chroma")

    if s.storage_backend == "azure_blob":
        cs = s.azure_storage_connection_string
        if cs and "AccountName=" not in cs:
            line(FAIL, "Blob Storage", "connection string looks wrong (no AccountName=)")
        elif not cs and not (s.azure_storage_account_url and s.azure_use_entra_id):
            line(FAIL, "Blob Storage", "AZURE_STORAGE_CONNECTION_STRING is empty")
        else:
            line(OK, "Blob Storage", f"containers {s.azure_blob_container}, {s.azure_blob_kb_container}")
    else:
        line(OFF, "Blob Storage", "using local .uploads folder")

    if placeholder(s.azure_docintel_endpoint):
        line(FAIL, "Document Intelligence", "AZURE_DOCINTEL_ENDPOINT still a placeholder")
    elif s.docintel_enabled:
        line(OK, "Document Intelligence", s.azure_docintel_model)
    else:
        line(OFF, "Document Intelligence", "using pypdf + Tesseract")

    ai = s.applicationinsights_connection_string
    if ai and not ai.startswith("InstrumentationKey="):
        line(FAIL, "Application Insights", "paste the whole connection string (starts with InstrumentationKey=)")
    else:
        line(OK if ai else OFF, "Application Insights", "configured" if ai else "no telemetry")

    line(OK if s.web_search_enabled else OFF, "Web search (Tavily)", "configured" if s.web_search_enabled else "")
    line(OK if s.langfuse_enabled else OFF, "Langfuse",
         ("configured, prompts and answers SENT (LANGFUSE_CAPTURE_CONTENT=true)" if s.langfuse_capture_content
          else "configured, prompts and answers redacted") if s.langfuse_enabled else "")
    line(OK if s.claim_check_enabled else OFF, "Claim check", "on" if s.claim_check_enabled else "")


def ping(name: str, fn) -> None:
    try:
        line(OK, name, fn() or "reachable")
    except Exception as exc:  # show the reason, never the secret
        msg = str(exc).splitlines()[0][:160] if str(exc) else type(exc).__name__
        line(FAIL, name, f"{type(exc).__name__}: {msg}")


def network_checks(s) -> None:
    print("\nConnections")

    def db():
        from sqlalchemy import text

        from medassist.db.session import get_engine
        with get_engine().connect() as c:
            c.execute(text("select 1"))
        return "connected"
    ping("Database", db)

    def chat():
        from medassist.llm import get_chat_model
        get_chat_model(temperature=0).invoke("Reply with OK.")
        return "chat deployment answered"

    def embed():
        from medassist.llm import get_embeddings
        return f"embedding size {len(get_embeddings().embed_query('ping'))}"
    ping("LLM chat", chat)
    ping("LLM embeddings", embed)

    if s.vector_backend == "azure_search" and not (s.azure_search_key or s.azure_use_entra_id):
        line(WARN, "AI Search", "skipped: no key yet")
    elif s.vector_backend == "azure_search":
        def search():
            from azure.search.documents.indexes import SearchIndexClient

            from medassist.azure_auth import key_or_entra
            names = list(SearchIndexClient(s.azure_search_endpoint, key_or_entra(s.azure_search_key)).list_index_names())
            mine = [n for n in names if n.startswith(s.azure_search_index_prefix)]
            return f"{len(names)} index(es); ours: {', '.join(mine) or 'none yet (created on first KB refresh)'}"
        ping("AI Search", search)

    if s.storage_backend == "azure_blob" and not (
            s.azure_storage_connection_string or (s.azure_storage_account_url and s.azure_use_entra_id)):
        line(WARN, "Blob Storage", "skipped: no connection string yet")
    elif s.storage_backend == "azure_blob":
        def blob():
            from medassist.documents.storage import _service_client
            svc = _service_client()
            have = {c.name for c in svc.list_containers()}
            want = [s.azure_blob_container, s.azure_blob_kb_container]
            missing = [c for c in want if c not in have]
            return "containers present" if not missing else f"will create on first upload: {', '.join(missing)}"
        ping("Blob Storage", blob)

    if s.docintel_enabled:
        def docintel():
            from azure.ai.documentintelligence import DocumentIntelligenceAdministrationClient

            from medassist.azure_auth import key_or_entra
            info = DocumentIntelligenceAdministrationClient(
                s.azure_docintel_endpoint, key_or_entra(s.azure_docintel_key)).get_resource_details()
            return f"custom models used {info.custom_document_models.count}/{info.custom_document_models.limit}"
        ping("Document Intelligence", docintel)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ping", action="store_true", help="also connect to every configured service")
    args = ap.parse_args()
    s = get_settings()
    static_checks(s)
    if args.ping:
        network_checks(s)
    print(f"\n{'All good.' if not problems else f'{problems} problem(s) to fix.'}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
