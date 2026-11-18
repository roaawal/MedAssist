"""Training data for Model A (embeddings) and the search-query half of Model B (Phase 5).

Step 1, questions: for each RA chunk not used by the test set, the model writes three different patient
questions the chunk answers, each in English, Modern Standard Arabic and Egyptian Arabic, plus the ideal English
search query. Written to train_questions.jsonl one chunk per line, so a stopped run resumes where it stopped.

Step 2, pairs: every chunk and every question is embedded once with the current embedding model. For each
question, the "hard negatives" are the chunks it looks most like that come from OTHER documents and are not
near-copies of the right chunk (a near-copy may well answer the question too, and would teach the model wrong).

    embedding_pairs.jsonl  {"anchor", "positive", "negatives", "lang", "chunk_id", "split", ...}   Model A
    query_pairs.jsonl      {"question", "lang", "search_query", "split", ...}                      Model B

Every row keeps its source code and reuse policy, so a source whose terms forbid AI training can be dropped
before a run. One document from each kind of source (drug labels, guidelines, patient pages, lab tests) goes to a
"dev" split, whole documents so no chunk leaks into training, which makes the dev score cover every kind.
"""
from __future__ import annotations

import hashlib
import json
import logging
from collections import Counter
from pathlib import Path
from typing import Callable, Iterable

from medassist.evals import LANGS
from medassist.evals.questions import MIN_CHUNK_CHARS, Chunk, _parse

log = logging.getLogger(__name__)

QUESTIONS_PER_CHUNK = 3
DEV_MAX_SHARE = 0.30  # a document bigger than this share of its group is never picked for dev
MIN_DOCS_FOR_DEV = 3  # a group with fewer documents has none to spare
NEGATIVES = 3
NEAR_COPY = 0.92  # chunk-to-chunk cosine above which a "negative" may answer the question too
DUPLICATE_QUESTION = 0.93  # question-to-question cosine above which two questions count as the same

# One style per question. The code picks three per chunk (evenly over the whole run), because left to itself the
# model writes the same mix every time ("My doctor said..." in nearly every chunk, never bare keywords).
STYLES = {
    "keywords": 'a few lowercase keywords with no grammar, as typed into a search box ("enbrel fridge how long")',
    "short": "a short, plain question",
    "personal": "a longer question with some personal context (age, how long they have had RA, what they take); "
                "vary it: not 45 years old and not methotrexate unless the passage is about methotrexate",
    "worried": "a worried or anxious question",
    "family": "a question about a family member (my mother, my husband, my son...)",
    "can_i": 'a "can I / should I" question about something the patient wants to do',
    "doctor": 'a question that starts from something the doctor said or decided ("My doctor said..."); only when the '
              "passage is about a decision a doctor makes, otherwise write a short, plain question instead",
}

TRAIN_PROMPT = """You write training questions for a patient-facing rheumatoid arthritis (RA) information app.
Read the PASSAGE. If it contains concrete, patient-relevant facts (not a reference list, author list, table of
contents, copyright notice or navigation text), write THREE different questions that a patient might ask and
that this passage answers, one in each of the three STYLES given, in that order. Cover different facts where
possible. Each question must be fully answered by the passage (no "why" questions the passage does not explain),
make sense on its own without the passage, and must not claim a doctor said something the passage does not say.

Write each question three ways, with the same meaning:
- "en": natural English, as a patient would type it.
- "ar": Modern Standard Arabic.
- "ar_eg": Egyptian colloquial Arabic, the way an Egyptian patient would really write it (everyday words, not a
  word-for-word translation). Keep drug names, test names and abbreviations the way Egyptians say them, usually in
  English (methotrexate, CRP, anti-CCP, DMARDs, biologics, NTM), rather than formal Arabic translations.
Keep the style in all three languages (keywords stay keywords).
Also write "search_query": the ideal short English search query for finding this passage.

Return ONLY a JSON object:
{"usable": true, "questions": [{"en": "...", "ar": "...", "ar_eg": "...", "search_query": "..."}, ...]}
or {"usable": false} when the passage has nothing a patient would ask about.
"""

_FIELDS = ("en", "ar", "ar_eg", "search_query")


# ---------------- step 1: questions ----------------
def styles_for(chunk_id: str) -> list[str]:
    """Three different styles for a chunk: stable (a hash of the id), and every style comes up about equally often."""
    names = list(STYLES)
    h = int(hashlib.sha256(chunk_id.encode("utf-8")).hexdigest()[:8], 16)
    first, step = h % len(names), 1 + (h // len(names)) % (len(names) - 1)  # 7 styles (prime): picks never repeat
    return [names[(first + i * step) % len(names)] for i in range(QUESTIONS_PER_CHUNK)]


def generate_questions(model, chunk: Chunk) -> dict | None:
    """Up to three questions for one chunk, or None when the chunk is unusable or the reply is malformed."""
    from langchain_core.messages import HumanMessage, SystemMessage

    styles = styles_for(chunk.chunk_id)
    wanted = "\n".join(f"{i}. {STYLES[s]}" for i, s in enumerate(styles, 1))
    reply = model.invoke([SystemMessage(TRAIN_PROMPT), HumanMessage(f"STYLES:\n{wanted}\n\nPASSAGE:\n{chunk.text}")])
    data = _parse(str(reply.content))
    questions = [{f: str(q[f]).strip() for f in _FIELDS} for q in data.get("questions") or []
                 if isinstance(q, dict) and all(str(q.get(f) or "").strip() for f in _FIELDS)]
    if not data.get("usable") or not questions:
        return None
    return {"chunk_id": chunk.chunk_id, "source_code": chunk.source_code, "reuse_policy": chunk.reuse_policy,
            "url": chunk.url, "title": chunk.title, "section": chunk.section,
            "questions": [{**q, "style": s} for q, s in zip(questions, styles)]}


def done_chunk_ids(path: Path) -> set[str]:
    """Chunks already handled in an earlier run (including the unusable ones, recorded with no questions)."""
    if not path.exists():
        return set()
    return {json.loads(line)["chunk_id"] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def training_chunks(chunks: Iterable[Chunk], held_out: set[str], policies: set[str] | None = None) -> list[Chunk]:
    """Chunks that may be used for training: long enough, not in the test set, and from an allowed source."""
    return [c for c in chunks if len(c.text) >= MIN_CHUNK_CHARS and c.chunk_id not in held_out
            and (policies is None or c.reuse_policy in policies)]


def run_questions(model, chunks: list[Chunk], path: Path, on_progress: Callable[[int, int], None] | None = None) -> int:
    """Append one line per chunk not yet done. Returns how many questions were written in this run."""
    done = done_chunk_ids(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with path.open("a", encoding="utf-8") as f:
        for i, chunk in enumerate([c for c in chunks if c.chunk_id not in done], 1):
            try:
                row = generate_questions(model, chunk)
            except Exception as exc:  # leave it out of the file, so the next run tries it again
                log.warning("Question generation failed for %s: %s", chunk.chunk_id, exc)
                continue
            row = row or {"chunk_id": chunk.chunk_id, "questions": []}  # unusable: remembered, not retried
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            written += len(row["questions"])
            if on_progress:
                on_progress(i, written)
    return written


# ---------------- step 2: pairs ----------------
_GROUP = {"drug_label": "drug", "drug_info": "drug", "guideline": "guideline", "guideline_pdf": "guideline",
          "review": "guideline", "lab_test": "lab", "lab_test_index": "lab"}  # anything else: patient pages


def dev_documents(chunks: Iterable[Chunk]) -> set[str]:
    """URLs of the documents held out for dev: one per kind of source, chosen by a hash of the URL (stable across
    runs). A document that is more than DEV_MAX_SHARE of its group is skipped, so one huge label cannot be the whole
    dev set; a group with fewer than MIN_DOCS_FOR_DEV documents keeps all of them for training."""
    groups: dict[str, Counter] = {}
    for c in chunks:
        groups.setdefault(_GROUP.get(c.doc_type, "patient"), Counter())[c.url] += 1
    dev: set[str] = set()
    for sizes in groups.values():
        if len(sizes) < MIN_DOCS_FOR_DEV:
            continue
        total = sum(sizes.values())
        for url in sorted(sizes, key=lambda u: hashlib.sha256(u.encode("utf-8")).hexdigest()):
            if sizes[url] <= DEV_MAX_SHARE * total:
                dev.add(url)
                break
    return dev


def _normalise(vectors):
    import numpy as np

    v = np.asarray(vectors, dtype="float32")
    return v / np.clip(np.linalg.norm(v, axis=1, keepdims=True), 1e-9, None)


def near_copy_groups(chunk_vecs) -> list[int]:
    """A group number per chunk: chunks that are near-copies of each other (cosine >= NEAR_COPY) share one.
    The same fact on two websites is one group; training must not treat one as a wrong answer for the other."""
    import numpy as np

    n = len(chunk_vecs)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in zip(*np.nonzero(np.triu(chunk_vecs @ chunk_vecs.T >= NEAR_COPY, k=1))):
        parent[find(int(i))] = find(int(j))
    return [find(i) for i in range(n)]


def build_pairs(question_rows: list[dict], chunks: dict[str, Chunk], embed: Callable[[list[str]], list],
                negatives: int = NEGATIVES) -> tuple[list[dict], list[dict], int]:
    """(embedding pairs, query pairs, questions dropped as duplicates). `embed(texts)` returns one vector per text.

    Each pair also carries [document, near-copy group] keys for its chunks, so training can leave out of a batch
    anything that may be a right answer too (same document, or the same fact on another site).

    Neighbouring chunks of one leaflet often produce almost the same question ("what if the solution is
    cloudy?"). Kept twice with different right answers, each would be trained as a wrong answer for the other,
    so only the first is kept.
    """
    import numpy as np

    rows = [r for r in question_rows if r.get("questions") and r["chunk_id"] in chunks]
    if not rows:
        return [], [], 0
    dev = dev_documents(chunks.values())
    ids = list(chunks)
    pos_of = {cid: i for i, cid in enumerate(ids)}
    chunk_vecs = _normalise(embed([chunks[c].text for c in ids]))
    copy_of = near_copy_groups(chunk_vecs)
    doc_of = {url: n for n, url in enumerate(dict.fromkeys(c.url for c in chunks.values()))}
    key = lambda j: [doc_of[chunks[ids[j]].url], copy_of[j]]  # noqa: E731  (which document, which near-copy group)
    texts = [(r, q, lang) for r in rows for q in r["questions"] for lang in LANGS]
    question_vecs = _normalise(embed([q[lang] for _, q, lang in texts]))
    sims = question_vecs @ chunk_vecs.T

    # Duplicates are judged on the English wording; a dropped question goes in all three languages.
    dropped: set[int] = set()
    kept = np.empty_like(question_vecs)  # filled in place: no copying as it grows
    kept_chunks: list[str] = []
    for i, (row, q, lang) in enumerate(texts):
        if lang != "en":
            continue
        k = len(kept_chunks)
        if k:
            hits = np.nonzero(kept[:k] @ question_vecs[i] >= DUPLICATE_QUESTION)[0]
            if any(kept_chunks[j] != row["chunk_id"] for j in hits):
                dropped.add(id(q))
                continue
        kept[k] = question_vecs[i]
        kept_chunks.append(row["chunk_id"])

    pairs, queries = [], []
    for (row, q, lang), scores in zip(texts, sims):
        if id(q) in dropped:
            continue
        positive = chunks[row["chunk_id"]]
        p = pos_of[row["chunk_id"]]
        near_copy = (chunk_vecs @ chunk_vecs[p]) >= NEAR_COPY
        negs, neg_keys = [], []
        for j in np.argsort(-scores):
            c = chunks[ids[j]]
            if c.url == positive.url or near_copy[j]:
                continue
            negs.append(c.text)
            neg_keys.append(key(j))
            if len(negs) == negatives:
                break
        meta = {"chunk_id": row["chunk_id"], "source_code": row.get("source_code", positive.source_code),
                "reuse_policy": row.get("reuse_policy", positive.reuse_policy), "split": "dev" if positive.url in dev else "train"}
        pairs.append({"anchor": q[lang], "positive": positive.text, "negatives": negs, "lang": lang, **meta,
                      "positive_key": key(p), "negative_keys": neg_keys})
        queries.append({"question": q[lang], "lang": lang, "search_query": q["search_query"], **meta})
    return pairs, queries, len(dropped)


def write_jsonl(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
