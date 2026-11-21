"""Per-patient answer cache: when a patient asks the same (or a very similar) question again, reuse their earlier
answer instead of searching and generating it anew.

What makes it safe for medical answers:
- Per patient only. One patient's answer is never shown to another.
- The emergency check and the routing step run on every message, before the cache is looked at. Only ordinary
  information answers are cached (route self_care in the General chat, self_care or ra in the RA chat); emergencies, symptom
  descriptions, RA screening questions, handoffs, image messages and "latest news" questions are always answered fresh.
- The match is on triage's stand-alone search query, not on the raw message, so a follow-up such as "and the side
  effects?" is matched on what it means in its conversation ("methotrexate side effects"), not on its words.
- The answer is reused only while the patient's profile, medical history, documents (labs, reports) and long-term
  memory (facts told in any chat) are the same as when it was written (`context_hash`), and for
  `answer_cache_ttl_days` at most.
- Any failure (embeddings, database) just means no cache: the turn is answered normally.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import re
from datetime import datetime, timedelta, timezone

from sqlalchemy import delete, select

from medassist.config import get_settings
from medassist.db.models import CachedAnswer
from medassist.db.session import session_scope

log = logging.getLogger(__name__)

# Information answers only. Turns where the patient describes symptoms (see_doctor, ra_possible) depend on details
# such as "3 days" against "3 weeks" that two similar queries can differ in, so they are always answered fresh.
CACHEABLE_ROUTES = {"general": {"self_care"}, "ra": {"self_care", "ra"}}
# Flags that describe this particular turn and must not be copied onto a reused answer.
_TURN_FLAGS = {"generation_ms", "emergency_context", "emergency_context_categories", "cached"}


def normalise(text: str) -> str:
    """Lower case, no punctuation, single spaces (Arabic letters are kept)."""
    return " ".join(re.sub(r"[^\w\s]", " ", (text or "").lower()).split())


def context_hash(mode: str, language: str, profile: dict, patient_docs: list[str],
                 memories: list[str] | None = None, intelligence: dict | None = None) -> str:
    """What the answer was based on besides the question: profile (with medical history), documents, and the facts
    the patient told the chat before (long-term memory and what is built from it)."""
    data = {"mode": mode, "language": language,
            "profile": {k: v for k, v in (profile or {}).items() if k != "name"}, "docs": patient_docs or [],
            "memories": memories or [], "intelligence": intelligence or {}}
    return hashlib.sha256(json.dumps(data, ensure_ascii=False, sort_keys=True, default=str).encode()).hexdigest()


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def _embed(text: str) -> list[float] | None:
    try:
        from medassist.llm import get_embeddings

        return list(get_embeddings().embed_query(text))
    except Exception as exc:
        log.warning("Answer cache: embedding failed, exact matches only: %s", exc)
        return None


def _aware(dt: datetime) -> datetime:
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)  # SQLite gives naive datetimes back


def lookup(patient_id: int, mode: str, language: str, query: str, ctx_hash: str) -> tuple[dict | None, dict]:
    """(the cached answer or None, the key to store this turn's answer under on a miss)."""
    s = get_settings()
    norm = normalise(query)
    key = {"query": norm, "context_hash": ctx_hash, "embedding": None}
    if not norm:
        return None, key
    cutoff = datetime.now(timezone.utc) - timedelta(days=s.answer_cache_ttl_days)
    with session_scope() as db:
        rows = [r for r in db.scalars(
            select(CachedAnswer).where(CachedAnswer.patient_id == patient_id, CachedAnswer.mode == mode,
                                       CachedAnswer.language == language, CachedAnswer.context_hash == ctx_hash)
            .order_by(CachedAnswer.id.desc()).limit(s.answer_cache_max_per_patient)
        ) if _aware(r.created_at) >= cutoff]
        best, score = next(((r, 1.0) for r in rows if r.query == norm), (None, 0.0))
        if best is None and rows:
            key["embedding"] = _embed(norm)
            if key["embedding"]:
                for r in rows:
                    sim = _cosine(key["embedding"], r.embedding) if r.embedding else 0.0
                    if sim >= s.answer_cache_threshold and sim > score:
                        best, score = r, sim
        if best is None:
            return None, key
        best.hits += 1
        return {"id": best.id, "answer": best.answer, "sources": best.sources or [], "flags": dict(best.flags or {}),
                "similarity": round(score, 4)}, key


def store(patient_id: int, mode: str, language: str, key: dict, answer: str, sources: list, flags: dict) -> None:
    """Save this turn's answer. Keeps at most `answer_cache_max_per_patient` answers per patient."""
    s = get_settings()
    if not key.get("query") or not answer:
        return
    embedding = key.get("embedding") or _embed(key["query"])
    with session_scope() as db:
        db.add(CachedAnswer(patient_id=patient_id, mode=mode, language=language, query=key["query"],
                            embedding=embedding, context_hash=key["context_hash"], answer=answer, sources=sources,
                            flags={k: v for k, v in (flags or {}).items() if k not in _TURN_FLAGS}))
        db.flush()
        keep = select(CachedAnswer.id).where(CachedAnswer.patient_id == patient_id) \
            .order_by(CachedAnswer.id.desc()).limit(s.answer_cache_max_per_patient)
        db.execute(delete(CachedAnswer).where(CachedAnswer.patient_id == patient_id, CachedAnswer.id.not_in(keep)))


def clear(patient_id: int | None = None) -> int:
    """Remove one patient's cached answers, or everyone's when patient_id is None. Returns how many."""
    query = delete(CachedAnswer)
    if patient_id is not None:
        query = query.where(CachedAnswer.patient_id == patient_id)
    with session_scope() as db:
        return db.execute(query).rowcount or 0

