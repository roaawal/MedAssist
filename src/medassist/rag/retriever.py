from __future__ import annotations

import hashlib
import logging
import math
import re
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from typing import Callable

from medassist.rag.vectorstore import KB, get_vectorstore

log = logging.getLogger(__name__)


@dataclass
class Source:
    title: str
    snippet: str
    url: str = ""
    publisher: str = ""
    year: str = ""
    origin: str = "kb"  # kb | web | patient_document
    page: int | None = None
    topic: str = ""
    doc_type: str = ""
    source_code: str = ""
    # Other sources that say nearly the same thing; folded into this one so they don't take a context slot.
    also_cited: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    def citation(self) -> dict:
        return {"title": self.title, "publisher": self.publisher, "url": self.url, "year": self.year,
                "source_code": self.source_code}


# Small, transparent boost so authoritative evidence wins ties (local stand-in for a reranker;
# on Azure use the AI Search semantic ranker instead).
DOC_TYPE_BOOST = {
    "guideline": 0.06, "guideline_pdf": 0.06, "drug_label": 0.04, "lab_test": 0.04,
    "drug_info": 0.03, "review": 0.02, "overview": 0.0, "fact_sheet": 0.0,
}
MAX_CHUNKS_PER_URL = 2

# Same fact, different site. Lexical fallback threshold is Jaccard overlap of content words.
LEXICAL_DUP_THRESHOLD = 0.6
SimilarFn = Callable[[int, int], bool]


def rerank(scored: list[tuple[Source, float]], k: int, similar: SimilarFn | None = None) -> list[Source]:
    """Order by relevance + authority, cap chunks per page, and fold cross-source near-duplicates.

    `similar(i, j)` compares candidates by their index in `scored`. When two chunks from *different* pages say
    nearly the same thing, the higher-ranked one (more relevant / more authoritative) keeps the slot and the other
    is attached to it as `also_cited`, so the freed slot goes to new information while agreement stays visible.
    """
    # Scale relative to the best hit so the boost means the same on every backend
    # (Chroma cosine ≈ 0.8, Azure hybrid RRF ≈ 0.03, semantic reranker / 4 ≈ 0.5–1).
    top = max((s for _, s in scored), default=0.0) or 1.0
    order = sorted(range(len(scored)),
                   key=lambda i: scored[i][1] / top + DOC_TYPE_BOOST.get(scored[i][0].doc_type, 0.0), reverse=True)
    out: list[tuple[int, Source]] = []
    per_url: dict[str, int] = {}
    seen: set = set()
    for i in order:
        src = scored[i][0]
        key = (src.url, src.snippet[:200])
        if key in seen:
            continue
        seen.add(key)
        if similar and _fold_into_kept(i, src, out, similar):
            continue
        if per_url.get(src.url or src.title, 0) >= MAX_CHUNKS_PER_URL:
            continue
        per_url[src.url or src.title] = per_url.get(src.url or src.title, 0) + 1
        out.append((i, src))
        if len(out) == k:
            break
    return [s for _, s in out]


def _fold_into_kept(i: int, src: Source, kept: list[tuple[int, Source]], similar: SimilarFn) -> bool:
    for j, k_src in kept:
        if (src.url or src.title) == (k_src.url or k_src.title):
            continue  # two sections of one page are not duplicates of each other
        if similar(i, j):
            same = {(c["url"] or c["title"]) for c in k_src.also_cited} | {k_src.url or k_src.title}
            if (src.url or src.title) not in same:
                k_src.also_cited.append(src.citation())
            return True
    return False


# ---------------- similarity ----------------
_WORD = re.compile(r"\w+", re.UNICODE)


def _words(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if len(w) > 2}


def lexical_similar(sources: list[Source], threshold: float = LEXICAL_DUP_THRESHOLD) -> SimilarFn:
    words = [_words(s.snippet) for s in sources]

    def sim(i: int, j: int) -> bool:
        a, b = words[i], words[j]
        return bool(a and b) and len(a & b) / len(a | b) >= threshold
    return sim


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


_EMBED_CACHE: OrderedDict[str, list[float]] = OrderedDict()
_EMBED_CACHE_MAX = 5000


def _embed_snippets(texts: list[str]) -> list[list[float]]:
    """Embeds chunk texts, caching by content hash (the same KB chunks come back again and again)."""
    from medassist.llm import get_embeddings

    keys = [hashlib.sha256(t.encode()).hexdigest() for t in texts]
    missing = list(dict.fromkeys(k for k in keys if k not in _EMBED_CACHE))
    if missing:
        by_key = dict(zip(keys, texts))
        for key, vec in zip(missing, get_embeddings().embed_documents([by_key[m] for m in missing])):
            _EMBED_CACHE[key] = vec
            if len(_EMBED_CACHE) > _EMBED_CACHE_MAX:
                _EMBED_CACHE.popitem(last=False)
    for key in keys:
        _EMBED_CACHE.move_to_end(key)
    return [_EMBED_CACHE[key] for key in keys]


def semantic_similar(sources: list[Source], threshold: float) -> SimilarFn:
    """Meaning-level comparison with the same embeddings model as the index; word overlap if that fails."""
    try:
        vecs = _embed_snippets([s.snippet for s in sources])
    except Exception as exc:
        log.warning("Duplicate check falling back to word overlap: %s", exc)
        return lexical_similar(sources)
    return lambda i, j: _cosine(vecs[i], vecs[j]) >= threshold


def _to_source(d) -> Source:
    m = d.metadata
    return Source(
        title=m.get("title", "Untitled"), snippet=d.page_content, url=m.get("url", ""),
        publisher=m.get("publisher", ""), year=str(m.get("year", "")), origin="kb", page=m.get("page"),
        topic=m.get("topic", ""), doc_type=m.get("doc_type", ""), source_code=m.get("source_code", ""),
    )


def retrieve(kb: KB, query: str, k: int = 5) -> list[Source]:
    from medassist.config import get_settings

    s = get_settings()
    vs = get_vectorstore(kb)
    try:
        pairs = vs.similarity_search_with_relevance_scores(query, k=max(s.retrieval_candidates or k * 2, k))
        cands = [(_to_source(d), score) for d, score in pairs]
        similar = semantic_similar([c for c, _ in cands], s.retrieval_dedup_threshold) if s.retrieval_dedup else None
        return rerank(cands, k, similar)
    except NotImplementedError:
        pass
    except Exception as exc:  # KB not ingested yet / no embeddings configured
        log.warning("Retrieval from %s failed: %s", kb, exc)
        return []
    try:
        return [_to_source(d) for d in vs.similarity_search(query, k=k)]
    except Exception as exc:
        log.warning("Retrieval from %s failed: %s", kb, exc)
        return []


# Characters of each source the writer and the claim checker see: a whole chunk (up to 1,200 characters of text)
# plus its heading path, which is long in some guidelines.
SNIPPET_CHARS = 1800


def format_context(sources: list[Source], max_chars: int = SNIPPET_CHARS) -> str:
    if not sources:
        return "(no sources retrieved)"
    blocks = []
    for i, s in enumerate(sources, 1):
        label = f"[{i}] {s.title}" + (f" — {s.publisher}" if s.publisher else "") + (f" ({s.year})" if s.year else "")
        if s.also_cited:
            label += "\n(The same information is also stated by: " + "; ".join(
                (c.get("publisher") or c.get("title") or "another source") for c in s.also_cited) + ")"
        blocks.append(f"{label}\n{s.snippet[:max_chars]}")
    return "\n\n".join(blocks)
