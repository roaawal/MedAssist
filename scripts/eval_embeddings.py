"""Compare embedding models on the Phase 2 test set (Model A's acceptance test).

    python scripts/eval_embeddings.py export                   # laptop: write the RA chunks (needs the database)
    python scripts/eval_embeddings.py score --model openai     # laptop: text-embedding-3-large (Azure keys in .env)
    python scripts/eval_embeddings.py score --model BAAI/bge-m3              # any machine with sentence-transformers
    python scripts/eval_embeddings.py score --model models/bge-m3-ra         # a fine-tuned model folder

`score` reads data/eval/results/ra_chunks.jsonl (made by `export`; it holds knowledge-base text, so it is not in git)
and data/eval/retrieval.jsonl. It prints "right document in the top 5" per language, the gap between languages, and
writes the details to data/eval/results/embeddings_<model>.json.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from medassist.evals.embedding_compare import LANGS, read_jsonl, score  # noqa: E402

RESULTS = ROOT / "data" / "eval" / "results"
CHUNKS_FILE = RESULTS / "ra_chunks.jsonl"
TEST_FILE = ROOT / "data" / "eval" / "retrieval.jsonl"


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


def run_score(args) -> None:
    if not CHUNKS_FILE.exists():
        sys.exit(f"{CHUNKS_FILE} not found. Run `export` on the machine with the database, and copy it here.")
    chunks, questions = read_jsonl(CHUNKS_FILE), read_jsonl(TEST_FILE)
    encode, short = _encoder(args.model, args.batch)
    began = time.time()
    chunk_vecs = encode([c["text"] for c in chunks])
    question_vecs = encode([row[lang] for row in questions for lang in LANGS])
    result = score(chunks, chunk_vecs, questions, question_vecs)
    print(f"\n{short}: {len(questions)} questions x {len(LANGS)} languages, {len(chunks)} chunks, "
          f"{time.time() - began:.0f} s")
    print("  language   right document in top 5   exact chunk in top 5   MRR")
    for lang, v in result["by_language"].items():
        print(f"  {lang:<9}  {v['doc_hit_at_5']:>8.1%}                {v['chunk_hit_at_5']:>8.1%}            "
              f"{v['mrr']:.3f}")
    gap = result["language_gap"] * 100
    each = all(v["doc_hit_at_5"] >= 0.90 for v in result["by_language"].values())
    print(f"  mean {result['mean_doc_hit_at_5']:.1%}   gap {gap:.1f} points   "
          f"plan line (each >= 90%, gap <= 3): {'met' if each and gap <= 3 else 'NOT met'}")
    out = RESULTS / f"embeddings_{short}.json"
    out.write_text(json.dumps({"model": args.model, **result}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  details (including every missed question) in {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="step", required=True)
    sub.add_parser("export")
    s = sub.add_parser("score")
    s.add_argument("--model", required=True, help="openai, a Hugging Face name, or a model folder")
    s.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    {"export": export, "score": run_score}[args.step](args)


if __name__ == "__main__":
    main()
