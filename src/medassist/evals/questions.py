"""Generate the retrieval test questions from the RA knowledge base.

For a sample of chunks, the model writes one question that the chunk answers, in English, Modern Standard Arabic
and Egyptian Arabic (same meaning), plus the ideal English search query. Each row remembers which chunk and which
document it came from, so the scorer can check whether search finds them again.

The same generator will later produce training data; chunks used here must be left out of training
(see `held_out_chunk_ids`).
"""
from __future__ import annotations

import json
import logging
import random
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import select

from medassist.db.models import KnowledgeDocument
from medassist.evals import QUESTIONS_FILE
from medassist.kb.index import build_chunks, kb_for

log = logging.getLogger(__name__)

MIN_CHUNK_CHARS = 300  # shorter pieces are usually headings, reference lists or boilerplate

GENERATE_PROMPT = """\
You write test questions for a patient-facing rheumatoid arthritis (RA) information app.
Read the PASSAGE. If it contains a concrete, patient-relevant fact (not a reference list, author list, table of
contents, copyright notice or navigation text), write ONE question that a patient might ask and that this
passage answers well. The question must make sense on its own, without the passage.

Write the same question three ways, with the same meaning:
- "en": natural English, as a patient would type it.
- "ar": Modern Standard Arabic.
- "ar_eg": Egyptian colloquial Arabic, the way an Egyptian patient would really write it (everyday words, not a
  word-for-word translation). Medical terms may stay in English if Egyptians usually say them that way
  (for example CRP, methotrexate).
Also write "search_query": the ideal short English search query for finding this passage.

Return ONLY a JSON object:
{"usable": true, "en": "...", "ar": "...", "ar_eg": "...", "search_query": "..."}
or {"usable": false} when the passage has nothing a patient would ask about.
"""


@dataclass
class Chunk:
    chunk_id: str
    text: str
    source_code: str
    url: str
    title: str
    section: str
    reuse_policy: str = ""  # of the source: ingest | ingest_after_review (recorded on training rows)
    doc_type: str = ""      # of the source: drug_label, guideline, overview, ... (used to spread the dev split)


def load_ra_chunks(db) -> list[Chunk]:
    """Chunks of the approved, current RA documents, rebuilt exactly as they were indexed."""
    docs = db.scalars(select(KnowledgeDocument).where(KnowledgeDocument.is_current.is_(True))).all()
    chunks: list[Chunk] = []
    for doc in docs:
        src = doc.source
        if kb_for(src) != "ra" or not doc.indexed_chunk_ids:  # only what is actually in the RA index
            continue
        ids, pieces = build_chunks(doc, src)
        for cid, piece in zip(ids, pieces):
            chunks.append(Chunk(cid, piece.page_content, src.source_code, doc.url, doc.title,
                                piece.metadata.get("section", ""), src.reuse_policy.value, src.doc_type))
    return chunks


def sample_chunks(chunks: list[Chunk], n: int, seed: int = 7) -> list[Chunk]:
    """Spread the sample across documents (round-robin), so one long guideline cannot dominate."""
    rng = random.Random(seed)
    by_doc: dict[str, list[Chunk]] = defaultdict(list)
    for c in chunks:
        if len(c.text) >= MIN_CHUNK_CHARS:
            by_doc[c.url].append(c)
    pools = [rng.sample(v, len(v)) for _, v in sorted(by_doc.items())]
    rng.shuffle(pools)
    picked: list[Chunk] = []
    while len(picked) < n and any(pools):
        for pool in pools:
            if pool and len(picked) < n:
                picked.append(pool.pop())
    return picked


def _parse(text: str) -> dict:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return {}
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}


def generate_row(model, chunk: Chunk) -> dict | None:
    """One test question for one chunk, or None when the chunk is unusable or the reply is malformed."""
    from langchain_core.messages import HumanMessage, SystemMessage

    reply = model.invoke([SystemMessage(GENERATE_PROMPT), HumanMessage(f"PASSAGE:\n{chunk.text}")])
    data = _parse(str(reply.content))
    fields = ("en", "ar", "ar_eg", "search_query")
    if not data.get("usable") or not all(str(data.get(f) or "").strip() for f in fields):
        return None
    return {
        "chunk_id": chunk.chunk_id, "source_code": chunk.source_code, "url": chunk.url, "title": chunk.title,
        "section": chunk.section, "chunk_head": chunk.text[:200],
        **{f: str(data[f]).strip() for f in fields},
        "reviewed": False,  # set to true once a clinician has checked the row
    }


def generate(model, chunks: list[Chunk], target: int, on_progress=None) -> list[dict]:
    rows: list[dict] = []
    for i, chunk in enumerate(chunks, 1):
        if len(rows) >= target:
            break
        try:
            row = generate_row(model, chunk)
        except Exception as exc:  # one failed call should not lose the whole run
            log.warning("Question generation failed for %s: %s", chunk.chunk_id, exc)
            row = None
        if row:
            row["id"] = f"Q{len(rows) + 1:03d}"
            rows.append(row)
        if on_progress:
            on_progress(i, len(rows))
    return rows


def write_rows(rows: list[dict], path: Path = QUESTIONS_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps({"id": row["id"], **{k: v for k, v in row.items() if k != "id"}},
                               ensure_ascii=False) + "\n")


def read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def held_out_chunk_ids(path: Path = QUESTIONS_FILE) -> set[str]:
    """Chunks used by the test set. Training data must not be generated from these."""
    return {row["chunk_id"] for row in read_rows(path)}
