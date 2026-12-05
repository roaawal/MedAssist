"""Shared driver for a knowledge-base refresh (used by scripts/kb_refresh.py and the admin page)."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Callable

from sqlalchemy import select

from medassist.config import get_settings
from medassist.db.models import KnowledgeSource
from medassist.db.session import init_db, session_scope
from medassist.kb.fetch import Fetcher
from medassist.kb.index import kb_for
from medassist.kb.pipeline import Outcome, is_due, refresh_source, reindex_source
from medassist.kb.registry import load_all_registries, load_registry, sync_registry



def run_refresh(
    *,
    registry: Path | None = None,
    codes: list[str] | None = None,
    only_due: bool = True,
    index: bool = True,
    reindex: bool = False,
    on_outcome: Callable[[Outcome], None] | None = None,
) -> Counter:
    """Sync the registry (default: every data/sources/*_sources.csv), then refresh sources (one DB transaction per
    source). Returns action counts.
    `reindex` also rebuilds the chunks of unchanged live pages (needs `index`)."""
    import time

    from medassist.observability import init_telemetry, span, track

    init_telemetry("kb-job")  # no-op if already initialised (e.g. inside the web app) or not configured
    started = time.perf_counter()
    init_db()
    specs = load_registry(Path(registry)) if registry else load_all_registries()
    if codes:
        specs = [s for s in specs if s.code in set(codes)]

    vectorstore_for = None
    if index:
        from medassist.rag.vectorstore import get_vectorstore

        vectorstore_for = get_vectorstore

    with session_scope() as db:
        sync_registry(db, specs)

    fetcher = Fetcher(delay_s=get_settings().kb_crawl_delay_s)
    totals: Counter = Counter()
    for spec in specs:
        with session_scope() as db:
            src = db.scalar(select(KnowledgeSource).where(KnowledgeSource.source_code == spec.code))
            if only_due and not codes and not is_due(src):
                totals["not_due"] += 1
                continue
            with span("kb_refresh_source", source_code=spec.code):
                outcomes = refresh_source(db, spec, src, fetcher, vectorstore_for=vectorstore_for)
                if reindex and vectorstore_for is not None:
                    db.flush()
                    done = {o.document_id for o in outcomes if o.action in ("new", "updated", "indexed")}
                    outcomes += [o for o in reindex_source(src, vectorstore_for(kb_for(src))) if o.document_id not in done]
            for o in outcomes:
                totals[o.action] += 1
                if o.action == "error":
                    track("kb_source_error", source_code=o.source_code, detail=o.detail[:200])
                if on_outcome:
                    on_outcome(o)
    track("kb_refresh", sources=len(specs), indexed=index, duration_s=int(time.perf_counter() - started),
          **{f"n_{k}": v for k, v in totals.items()})
    return totals


def embeddings_configured() -> bool:
    s = get_settings()
    return s.azure_openai_enabled
