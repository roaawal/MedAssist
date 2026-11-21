"""Compare embedding models on the Phase 2 test set (Model A's acceptance test).

    python scripts/eval_embeddings.py export                   # laptop: write the RA chunks (needs the database)
    python scripts/eval_embeddings.py prepare                  # laptop: same-fact map + the app's English queries
    python scripts/eval_embeddings.py score --model openai     # laptop: text-embedding-3-large (Azure keys in .env)
    python scripts/eval_embeddings.py score --model BAAI/bge-m3              # any machine with sentence-transformers
    python scripts/eval_embeddings.py score --model roaa2/bge-m3-ra          # a fine-tuned model (name or folder)

`score` reads data/eval/results/ra_chunks.jsonl (made by `export`; it holds knowledge-base text, so it is not in git)
and data/eval/retrieval.jsonl, plus same_facts.json and english_queries.json when `prepare` has made them (copy all
three to the VM). It prints "right document in the top 5" per language three ways:
  strict         the expected website only (the original Phase 2 rule)
  same fact      another website stating the same fact also counts, as the app folds them ("also stated by")
  English query  searching with the app's own English query instead of the raw question (same-fact rule)
and writes the details to data/eval/results/embeddings_<model>.json.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from medassist.evals.embedding_compare import LANGS, read_jsonl, same_fact_urls, score  # noqa: E402

RESULTS = ROOT / "data" / "eval" / "results"
CHUNKS_FILE = RESULTS / "ra_chunks.jsonl"
SAME_FACTS_FILE = RESULTS / "same_facts.json"
QUERIES_FILE = RESULTS / "english_queries.json"
TEST_FILE = ROOT / "data" / "eval" / "retrieval.jsonl"
TRIAGE_LANG = {"en": "en", "ar": "ar", "ar_eg": "ar-eg"}


def export(args) -> None:
    from medassist.db.session import session_scope
    from medassist.evals.questions import load_ra_chunks

    with session_scope() as db:
        chunks = load_ra_chunks(db)
    if not chunks:
        sys.exit("No indexed RA chunks found. Is the database running?")
    RESULTS.mkdir(parents=True, exist_ok=True)
    with CHUNKS_FILE.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps({"chunk_id": c.chunk_id, "url": c.url, "source_code": c.source_code, "text": c.text},
                               ensure_ascii=False) + "\n")
    print(f"Wrote {len(chunks)} chunks from {len({c.url for c in chunks})} documents to {CHUNKS_FILE}")


def prepare(args) -> None:
    """Both extras, made once with the app's own models so every embedding model is judged by the same rules."""
    from medassist.graphs.chat import triage
    from medassist.llm import get_embeddings

    chunks, questions = read_jsonl(CHUNKS_FILE), read_jsonl(TEST_FILE)
    emb = get_embeddings()
    vecs = [v for i in range(0, len(chunks), 256) for v in emb.embed_documents([c["text"] for c in chunks[i:i + 256]])]
    facts = same_fact_urls(chunks, vecs)
    SAME_FACTS_FILE.write_text(json.dumps(facts, indent=1), encoding="utf-8")
    print(f"{len(facts)} of {len(chunks)} chunks state a fact that another website also states -> {SAME_FACTS_FILE}")

    queries = json.loads(QUERIES_FILE.read_text(encoding="utf-8")) if QUERIES_FILE.exists() else {}
    todo = [(row, lang) for row in questions for lang in LANGS if f"{row['id']}:{lang}" not in queries]
    for i, (row, lang) in enumerate(todo, 1):
        state = {"question": row[lang], "language": TRIAGE_LANG[lang], "history": [], "prior_cues": []}
        queries[f"{row['id']}:{lang}"] = triage(state, config={})["search_query"]
        if i % 25 == 0 or i == len(todo):
            QUERIES_FILE.write_text(json.dumps(queries, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"\r  English queries {i}/{len(todo)}", end="", flush=True)
    print(f"\n{len(queries)} English queries -> {QUERIES_FILE}")


def _encoder(name: str, batch: int):
    """A function texts -> vectors for the model, and a short name for the results file."""
    if name == "openai":
        from medassist.llm import get_embeddings

        emb = get_embeddings()
        return (lambda texts: [v for i in range(0, len(texts), 256) for v in emb.embed_documents(texts[i:i + 256])],
                "text-embedding-3-large")
    import torch
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(name, device=device)
    model.max_seq_length = 512
    if device == "cuda":
        model.half()
    print(f"{name} on {device}")
    return (lambda texts: model.encode(texts, batch_size=batch, normalize_embeddings=True, show_progress_bar=True),
            Path(name).name)


def _line(mode: str, result: dict) -> str:
    v = result["by_language"]
    each = all(x["doc_hit_at_5"] >= 0.90 for x in v.values())
    gap = result["language_gap"] * 100
    return (f"  {mode:<14} {v['en']['doc_hit_at_5']:>6.1%} {v['ar']['doc_hit_at_5']:>7.1%} "
            f"{v['ar_eg']['doc_hit_at_5']:>7.1%}   {result['mean_doc_hit_at_5']:>6.1%}  {gap:>4.1f}   "
            f"{'met' if each and gap <= 3 else 'NOT met'}")


def run_score(args) -> None:
    if not CHUNKS_FILE.exists():
        sys.exit(f"{CHUNKS_FILE} not found. Run `export` on the machine with the database, and copy it here.")
    chunks, questions = read_jsonl(CHUNKS_FILE), read_jsonl(TEST_FILE)
    facts = json.loads(SAME_FACTS_FILE.read_text(encoding="utf-8")) if SAME_FACTS_FILE.exists() else None
    queries = json.loads(QUERIES_FILE.read_text(encoding="utf-8")) if QUERIES_FILE.exists() else None
    encode, short = _encoder(args.model, args.batch)
    began = time.time()
    chunk_vecs = encode([c["text"] for c in chunks])
    question_vecs = encode([row[lang] for row in questions for lang in LANGS])
    results = {"strict": score(chunks, chunk_vecs, questions, question_vecs)}
    if facts is not None:
        results["same fact"] = score(chunks, chunk_vecs, questions, question_vecs, same_facts=facts)
    if queries is not None:
        query_vecs = encode([queries.get(f"{row['id']}:{lang}") or row[lang] for row in questions for lang in LANGS])
        results["English query"] = score(chunks, chunk_vecs, questions, query_vecs, same_facts=facts)
    print(f"\n{short}: {len(questions)} questions x {len(LANGS)} languages, {len(chunks)} chunks, "
          f"{time.time() - began:.0f} s.  Right document in the top 5:")
    print(f"  {'':<14} {'en':>6} {'ar':>7} {'ar_eg':>7}   {'mean':>6}  {'gap':>4}   plan line")
    for mode, result in results.items():
        print(_line(mode, result))
    if facts is None or queries is None:
        print("  (run `prepare` on the laptop and copy same_facts.json and english_queries.json here for the other rows)")
    out = RESULTS / f"embeddings_{short}.json"
    out.write_text(json.dumps({"model": args.model, **results["strict"], "modes": results}, ensure_ascii=False,
                              indent=2), encoding="utf-8")
    print(f"  details (including every missed question and what was found instead) in {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="step", required=True)
    sub.add_parser("export")
    sub.add_parser("prepare")
    s = sub.add_parser("score")
    s.add_argument("--model", required=True, help="openai, a Hugging Face name, or a model folder")
    s.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    {"export": export, "prepare": prepare, "score": run_score}[args.step](args)


if __name__ == "__main__":
    main()
