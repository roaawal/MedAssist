"""Compare embedding models on the Phase 2 test set: pure vector search over the whole RA knowledge base.

Every RA chunk and every test question (English, Modern Standard Arabic, Egyptian Arabic) is embedded with the model
under test; each question's top 5 chunks by cosine are checked the Phase 2 way: is a chunk of the right document
among them ("doc"), and is the exact chunk ("chunk")? No hybrid search, no re-ranker: only the embeddings differ,
so the comparison is fair. Needs only numpy, so it also runs on a bare GPU or CPU machine.

Two optional extras, both computed once on the laptop and copied with the chunks:
- same facts: for each chunk, the other documents that state the same fact (text-embedding-3-large cosine >= 0.90,
  the rule the app uses to fold sources). With it, a top-5 chunk from another site that says the same thing counts
  as finding the right document, as it does in the app ("also stated by"). One fixed rule for every model.
- English queries: the app's triage step's English search query for each test question. With it, each model is
  also scored searching with that query instead of the raw question (what the app actually searches with).
"""
from __future__ import annotations

import json
from pathlib import Path

LANGS = ("en", "ar", "ar_eg")
TOP_K = 5
SAME_FACT = 0.90  # embedding cosine above which two chunks count as the same fact


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def unit(vectors):
    import numpy as np

    v = np.asarray(vectors, dtype=np.float32)
    return v / np.clip(np.linalg.norm(v, axis=1, keepdims=True), 1e-12, None)


def same_fact_urls(chunks: list[dict], vectors, threshold: float = SAME_FACT) -> dict[str, list[str]]:
    """chunk_id -> URLs of OTHER documents with a chunk at or above the threshold (same fact, another site)."""
    import numpy as np

    v = unit(vectors)
    sims = v @ v.T
    out = {}
    for i, c in enumerate(chunks):
        urls = {chunks[j]["url"] for j in np.nonzero(sims[i] >= threshold)[0] if chunks[j]["url"] != c["url"]}
        if urls:
            out[c["chunk_id"]] = sorted(urls)
    return out


def score(chunks: list[dict], chunk_vecs, questions: list[dict], question_vecs, k: int = TOP_K,
          same_facts: dict[str, list[str]] | None = None) -> dict:
    """chunks: {"chunk_id", "url"}; questions: test rows; question_vecs: one per (row, language) in LANGS order.
    With `same_facts`, a top-k chunk whose fact also appears in the right document counts as finding it."""
    import numpy as np

    same_facts = same_facts or {}
    sims = unit(question_vecs) @ unit(chunk_vecs).T
    top = np.argsort(-sims, axis=1)[:, :k]
    per_lang = {lang: {"doc": 0, "chunk": 0, "rr": 0.0, "n": 0} for lang in LANGS}
    misses = []
    for qi, (row, lang) in enumerate((r, lang) for r in questions for lang in LANGS):
        found = [chunks[j] for j in top[qi]]
        rank = next((i for i, c in enumerate(found, 1)
                     if c["url"] == row["url"] or row["url"] in same_facts.get(c["chunk_id"], ())), None)
        s = per_lang[lang]
        s["n"] += 1
        s["doc"] += rank is not None
        s["chunk"] += any(c["chunk_id"] == row["chunk_id"] for c in found)
        s["rr"] += 1 / rank if rank else 0.0
        if rank is None:
            misses.append({"id": row["id"], "lang": lang, "question": row[lang],
                           "found": [c["chunk_id"] for c in found]})
    out = {lang: {"doc_hit_at_5": round(s["doc"] / s["n"], 3), "chunk_hit_at_5": round(s["chunk"] / s["n"], 3),
                  "mrr": round(s["rr"] / s["n"], 3), "n": s["n"]} for lang, s in per_lang.items() if s["n"]}
    hits = [v["doc_hit_at_5"] for v in out.values()]
    return {"by_language": out, "mean_doc_hit_at_5": round(sum(hits) / len(hits), 3),
            "language_gap": round(max(hits) - min(hits), 3), "misses": misses}
