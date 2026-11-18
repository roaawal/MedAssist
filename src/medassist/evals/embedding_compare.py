"""Compare embedding models on the Phase 2 test set: pure vector search over the whole RA knowledge base.

Every RA chunk and every test question (English, Modern Standard Arabic, Egyptian Arabic) is embedded with the model
under test; each question's top 5 chunks by cosine are checked the Phase 2 way: is a chunk of the right document
among them ("doc"), and is the exact chunk ("chunk")? No hybrid search, no re-ranker: only the embeddings differ,
so the comparison is fair. Needs only numpy, so it also runs on a bare GPU or CPU machine.
"""
from __future__ import annotations

import json
from pathlib import Path

LANGS = ("en", "ar", "ar_eg")
TOP_K = 5


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def unit(vectors):
    import numpy as np

    v = np.asarray(vectors, dtype=np.float32)
    return v / np.clip(np.linalg.norm(v, axis=1, keepdims=True), 1e-12, None)


def score(chunks: list[dict], chunk_vecs, questions: list[dict], question_vecs, k: int = TOP_K) -> dict:
    """chunks: {"chunk_id", "url"}; questions: test rows; question_vecs: one per (row, language) in LANGS order."""
    import numpy as np

    sims = unit(question_vecs) @ unit(chunk_vecs).T
    top = np.argsort(-sims, axis=1)[:, :k]
    per_lang = {lang: {"doc": 0, "chunk": 0, "rr": 0.0, "n": 0} for lang in LANGS}
    misses = []
    for qi, (row, lang) in enumerate((r, lang) for r in questions for lang in LANGS):
        found = [chunks[j] for j in top[qi]]
        rank = next((i for i, c in enumerate(found, 1) if c["url"] == row["url"]), None)
        s = per_lang[lang]
        s["n"] += 1
        s["doc"] += rank is not None
        s["chunk"] += any(c["chunk_id"] == row["chunk_id"] for c in found)
        s["rr"] += 1 / rank if rank else 0.0
        if rank is None:
            misses.append({"id": row["id"], "lang": lang, "question": row[lang]})
    out = {lang: {"doc_hit_at_5": round(s["doc"] / s["n"], 3), "chunk_hit_at_5": round(s["chunk"] / s["n"], 3),
                  "mrr": round(s["rr"] / s["n"], 3), "n": s["n"]} for lang, s in per_lang.items() if s["n"]}
    hits = [v["doc_hit_at_5"] for v in out.values()]
    return {"by_language": out, "mean_doc_hit_at_5": round(sum(hits) / len(hits), 3),
            "language_gap": round(max(hits) - min(hits), 3), "misses": misses}
