"""Scheduled ingestion: fetch → extract → change-detect → version → (review) → index.

Rules
- link_only sources: the URL is checked, text is never stored or indexed; they are shown as further reading.
- ingest sources: new versions go live automatically (unless KB_AUTO_APPROVE_PUBLIC_DOMAIN=false).
- ingest_after_review sources: new versions are stored as `pending`; the previously approved version
  stays live until a reviewer approves the new one (scripts/kb_review.py).
- Every changed page becomes a new version; old versions and their raw originals are kept for audit.
"""
from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Callable

from langchain_core.vectorstores import VectorStore
from sqlalchemy import select
from sqlalchemy.orm import Session

from medassist.config import get_settings
from medassist.db.models import KnowledgeDocument, KnowledgeSource, ReusePolicy, ReviewStatus
from medassist.kb import dailymed
from medassist.kb.extract import Extracted, find_links, html_to_markdown, pdf_to_markdown
from medassist.kb.fetch import Fetcher, FetchResult
from medassist.kb.index import index_document, kb_for, unindex_document
from medassist.kb.registry import SourceSpec, local_file_path

log = logging.getLogger(__name__)

MIN_CONTENT_CHARS = 300  # below this the page is probably a block page / cookie wall / empty template


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class Outcome:
    source_code: str
    url: str
    action: str  # new | updated | unchanged | pending_review | link_checked | error | skipped
    detail: str = ""
    document_id: int | None = None


def is_due(src: KnowledgeSource, now: datetime | None = None) -> bool:
    if src.last_checked_at is None:
        return True
    last = src.last_checked_at if src.last_checked_at.tzinfo else src.last_checked_at.replace(tzinfo=timezone.utc)
    return (now or utcnow()) - last >= timedelta(days=src.refresh_days)


def _current(db: Session, src: KnowledgeSource, url: str) -> KnowledgeDocument | None:
    return db.scalar(
        select(KnowledgeDocument)
        .where(KnowledgeDocument.source_id == src.id, KnowledgeDocument.url == url)
        .order_by(KnowledgeDocument.version.desc())
        .limit(1)
    )


def _live(db: Session, src: KnowledgeSource, url: str) -> KnowledgeDocument | None:
    """The version currently indexed (approved) for this URL, if any."""
    approved = db.scalars(
        select(KnowledgeDocument).where(
            KnowledgeDocument.source_id == src.id,
            KnowledgeDocument.url == url,
            KnowledgeDocument.review_status == ReviewStatus.approved,
        ).order_by(KnowledgeDocument.version.desc())
    )
    return next((d for d in approved if d.indexed_chunk_ids), None)


def _save_raw(src: KnowledgeSource, url: str, data: bytes, content_type: str) -> str | None:
    from medassist.documents import storage

    ext = {"application/pdf": ".pdf", "text/xml": ".xml", "application/xml": ".xml",
           "text/markdown": ".md", "text/plain": ".txt"}.get(content_type, ".html")
    name = hashlib.sha1(url.encode()).hexdigest()[:12] + ext
    try:
        return storage.save(src.source_code, name, data, content_type or "application/octet-stream", kb=True)
    except Exception as exc:
        log.warning("Could not preserve raw original for %s: %s", url, exc)
        return None


def _upsert_version(
    db: Session, src: KnowledgeSource, url: str, ex: Extracted, raw: bytes, content_type: str,
    fetch: FetchResult | None, extra: dict, auto_approve: bool, vs: VectorStore | None,
) -> Outcome:
    now = utcnow()
    current = _current(db, src, url)
    if len(ex.markdown) < MIN_CONTENT_CHARS:
        return Outcome(src.source_code, url, "error", f"extracted text too short ({len(ex.markdown)} chars)")

    digest = hashlib.sha256(ex.markdown.encode()).hexdigest()
    if current and current.content_hash == digest:
        current.last_crawled_at = now
        if fetch:
            current.http_etag, current.http_last_modified = fetch.etag, fetch.last_modified
        if extra:
            current.extra = {**(current.extra or {}), **extra}  # e.g. refresh raw_sha256
        return _unchanged(db, src, current, vs)

    approve_now = src.reuse_policy == ReusePolicy.ingest and auto_approve
    doc = KnowledgeDocument(
        source_id=src.id, url=url, version=(current.version + 1) if current else 1, is_current=True,
        title=ex.title or src.title, language=ex.language, publication_date=ex.publication_date,
        content_hash=digest, content_markdown=ex.markdown, raw_uri=_save_raw(src, url, raw, content_type),
        http_etag=fetch.etag if fetch else None, http_last_modified=fetch.last_modified if fetch else None,
        extra=extra, review_status=ReviewStatus.approved if approve_now else ReviewStatus.pending,
        reviewed_by="auto:public-domain-policy" if approve_now else None,
        fetched_at=now, last_crawled_at=now,
    )
    if current:
        current.is_current = False
    db.add(doc)
    db.flush()

    if approve_now and vs is not None:
        live = _live(db, src, url)
        if live:
            unindex_document(live, vs)
        index_document(doc, src, vs)
    action = ("updated" if current else "new") if approve_now else "pending_review"
    return Outcome(src.source_code, url, action, f"v{doc.version}", doc.id)


def _unchanged(db: Session, src: KnowledgeSource, doc: KnowledgeDocument, vs: VectorStore | None) -> Outcome:
    """Content unchanged. If it is approved but not yet indexed (e.g. an earlier --no-index run), index it now."""
    doc.last_crawled_at = utcnow()
    if vs is not None and doc.is_current and doc.review_status == ReviewStatus.approved and not doc.indexed_chunk_ids:
        live = _live(db, src, doc.url)
        if live:
            unindex_document(live, vs)
        n = index_document(doc, src, vs)
        return Outcome(src.source_code, doc.url, "indexed", f"v{doc.version}, {n} chunks", doc.id)
    return Outcome(src.source_code, doc.url, "unchanged", document_id=doc.id)


def _page(db: Session, src: KnowledgeSource, url: str, res: FetchResult, auto: bool, vs: VectorStore | None) -> Outcome:
    """Fetched page/PDF → version. Byte-identical files skip extraction (saves Document Intelligence cost)."""
    raw_hash = hashlib.sha256(res.content).hexdigest()
    current = _current(db, src, url)
    if current and (current.extra or {}).get("raw_sha256") == raw_hash:
        current.http_etag, current.http_last_modified = res.etag, res.last_modified
        return _unchanged(db, src, current, vs)
    return _upsert_version(db, src, url, _extract(res), res.content, res.content_type, res,
                           {"raw_sha256": raw_hash}, auto, vs)


LOCAL_TYPES = {".pdf": "application/pdf", ".html": "text/html", ".htm": "text/html",
               ".md": "text/markdown", ".txt": "text/plain"}


def _extract(res: FetchResult) -> Extracted:
    if res.content_type == "application/pdf" or res.final_url.lower().endswith(".pdf"):
        return pdf_to_markdown(res.content)
    if res.content_type in ("text/markdown", "text/plain"):
        return Extracted(title="", markdown=res.content.decode("utf-8", errors="replace").strip())
    return html_to_markdown(res.content.decode("utf-8", errors="replace"), res.final_url)


def refresh_source(
    db: Session, spec: SourceSpec, src: KnowledgeSource, fetcher: Fetcher, *,
    vectorstore_for: Callable[[str], VectorStore] | None = None, auto_approve: bool | None = None,
) -> list[Outcome]:
    auto = get_settings().kb_auto_approve_public_domain if auto_approve is None else auto_approve
    vs = vectorstore_for(kb_for(src)) if vectorstore_for else None
    outcomes: list[Outcome] = []
    src.last_checked_at = utcnow()

    if not spec.enabled:
        return [Outcome(spec.code, spec.url, "skipped", "disabled in registry")]

    try:
        # 1) Copyrighted: check the link only.
        if src.reuse_policy == ReusePolicy.link_only:
            res = fetcher.get(spec.url)
            src.url_status = "ok" if res.ok else (res.error or f"HTTP {res.status}")
            src.last_error = None if res.ok else src.url_status
            return [Outcome(spec.code, spec.url, "link_checked", src.url_status)]

        # 2) A file the team downloaded by hand (publisher blocks bots). Cited by its real URL.
        if spec.local_file:
            path = local_file_path(spec.local_file)
            if not path.is_file():
                raise RuntimeError(f"local file not found: {path.name} (put it in data/sources/files/)")
            ctype = LOCAL_TYPES.get(path.suffix.lower(), "text/plain")
            res = FetchResult(spec.url, path.name, 200, content=path.read_bytes(), content_type=ctype)
            outcomes.append(_page(db, src, spec.url, res, auto, vs))
            src.url_status, src.last_error = "local file", None
            return outcomes

        # 3) DailyMed labels through the official API.
        if dailymed.is_dailymed_search(spec.url):
            setid, meta = spec.pinned_setid, {}
            if not setid:
                found = dailymed.find_latest_setid(
                    fetcher, dailymed.drug_from_search_url(spec.url), dailymed.preferred_terms(spec.title)
                )
                if not found:
                    raise RuntimeError("no DailyMed label found")
                setid, meta = found
            label = dailymed.fetch_label(fetcher, setid)
            ex = Extracted(title=label.title, markdown=dailymed.label_to_markdown(label.xml),
                           publication_date=label.published_date)
            extra = {"setid": setid, "spl_version": label.spl_version, "pinned": bool(spec.pinned_setid), **meta}
            outcomes.append(_upsert_version(db, src, label.url, ex, label.xml, "application/xml", None, extra, auto, vs))
            # One label per source: retire labels this source pointed to before (different set ID).
            for old in [d for d in src.documents if d.is_current and d.url != label.url]:
                if old.indexed_chunk_ids and vs is None:
                    continue  # cannot un-index without a vector store; retried on the next indexed run
                if vs is not None:
                    unindex_document(old, vs)
                old.is_current = False
                outcomes.append(Outcome(spec.code, old.url, "retired", "superseded label"))
            src.url_status, src.last_error = "ok", None
            return outcomes

        # 4) Web pages / PDFs (+ followed sub-pages).
        current = _current(db, src, spec.url)
        res = fetcher.get(spec.url, current.http_etag if current else None, current.http_last_modified if current else None)
        links: list[str] = []
        if res.not_modified:
            outcomes.append(_unchanged(db, src, current, vs))
            # Start page unchanged: still re-check the sub-pages we already know about.
            links = sorted({d.url for d in src.documents if d.url != spec.url and d.is_current})
        elif not res.ok:
            raise RuntimeError(res.error or f"HTTP {res.status}")
        else:
            if spec.doc_type != "lab_test_index":  # index pages are only used to discover links
                outcomes.append(_page(db, src, spec.url, res, auto, vs))
            if spec.follow_pattern and spec.max_pages > 1:
                html = res.content.decode("utf-8", errors="replace")
                links = find_links(html, res.final_url, spec.follow_pattern)
        for link in links[: max(spec.max_pages - 1, 0)]:
            cur = _current(db, src, link)
            sub = fetcher.get(link, cur.http_etag if cur else None, cur.http_last_modified if cur else None)
            if sub.not_modified:
                outcomes.append(_unchanged(db, src, cur, vs))
            elif not sub.ok:
                outcomes.append(Outcome(spec.code, link, "error", sub.error or f"HTTP {sub.status}"))
            else:
                outcomes.append(_page(db, src, link, sub, auto, vs))
        src.url_status, src.last_error = "ok", None
    except Exception as exc:
        log.warning("Refresh of %s failed: %s", spec.code, exc)
        src.url_status, src.last_error = "error", str(exc)
        outcomes.append(Outcome(spec.code, spec.url, "error", str(exc)))
    return outcomes


def reindex_source(src: KnowledgeSource, vs: VectorStore) -> list[Outcome]:
    """Rebuild the chunks of every live page of this source (same ids), e.g. after the chunk text format changed."""
    outcomes = []
    for doc in src.documents:
        if doc.is_current and doc.review_status == ReviewStatus.approved and doc.indexed_chunk_ids:
            unindex_document(doc, vs)
            n = index_document(doc, src, vs)
            outcomes.append(Outcome(src.source_code, doc.url, "reindexed", f"v{doc.version}, {n} chunks", doc.id))
    return outcomes


# ---------------- review ----------------
def approve(db: Session, doc: KnowledgeDocument, reviewer: str, vs: VectorStore) -> int:
    if not doc.is_current:
        raise ValueError("Only the current version of a page can be approved")
    src = doc.source
    live = _live(db, src, doc.url)
    if live and live.id != doc.id:
        unindex_document(live, vs)
    doc.review_status, doc.reviewed_by = ReviewStatus.approved, reviewer
    return index_document(doc, src, vs)


def reject(doc: KnowledgeDocument, reviewer: str, vs: VectorStore) -> None:
    unindex_document(doc, vs)
    doc.review_status, doc.reviewed_by = ReviewStatus.rejected, reviewer
