"""Generate the fine-tuning data (Phase 5, step 1).

    python scripts/ft_generate.py questions              # all usable RA chunks; resumes if stopped
    python scripts/ft_generate.py questions --limit 20   # quick trial on 20 chunks
    python scripts/ft_generate.py questions --restart    # start again (the earlier file is kept as .bak)
    python scripts/ft_generate.py questions --public-only
    python scripts/ft_generate.py pairs                  # embed + hard negatives -> embedding_pairs / query_pairs

Needs the database with approved RA documents, the chat model and the embedding model (AZURE_OPENAI_* in .env).
Chunks used by the test set (data/eval/retrieval.jsonl) are never used here.
Output goes to data/finetuning/ (generated files are not tracked by git). See data/finetuning/README.md.
"""
import argparse
import logging
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medassist.db.session import session_scope  # noqa: E402
from medassist.evals.questions import held_out_chunk_ids, load_ra_chunks, sample_chunks  # noqa: E402
from medassist.finetune import PAIRS_FILE, QUERIES_FILE, QUESTIONS_FILE  # noqa: E402
from medassist.finetune.data import build_pairs, read_jsonl, run_questions, training_chunks, write_jsonl  # noqa: E402
from medassist.observability import quiet_library_logs  # noqa: E402

BATCH = 256


def _chunks(public_only: bool):
    with session_scope() as db:
        chunks = load_ra_chunks(db)
    if not chunks:
        sys.exit("No indexed RA chunks found. Approve RA sources on the Knowledge Base page first.")
    held_out = held_out_chunk_ids()
    usable = training_chunks(chunks, held_out, {"ingest"} if public_only else None)
    by_policy = Counter(c.reuse_policy for c in usable)
    print(f"{len(chunks)} RA chunks; {len(held_out)} kept out for the test set; {len(usable)} usable for training "
          f"({', '.join(f'{k} {v}' for k, v in sorted(by_policy.items()))}).")
    return usable


def questions(args) -> None:
    from medassist.llm import get_chat_model

    usable = _chunks(args.public_only)
    if args.restart and QUESTIONS_FILE.exists():
        backup = QUESTIONS_FILE.with_name(f"train_questions.{datetime.now():%Y%m%d_%H%M%S}.bak.jsonl")
        QUESTIONS_FILE.rename(backup)
        print(f"Moved the earlier questions to {backup.name}; starting again.")
    if args.limit:  # a trial: spread over documents, not the first chunks of one long label
        usable = sample_chunks(usable, args.limit)
    print(f"Writing questions for up to {len(usable)} chunks to {QUESTIONS_FILE} (skips chunks already done)…")
    n = run_questions(get_chat_model(temperature=0.7), usable, QUESTIONS_FILE,
                      on_progress=lambda i, q: print(f"\r  {i} chunks, {q} questions", end="", flush=True))
    print(f"\nAdded {n} questions (x3 languages). Run `pairs` next.")


def pairs(args) -> None:
    from medassist.llm import get_embeddings

    rows = read_jsonl(QUESTIONS_FILE)
    if not rows:
        sys.exit(f"No questions in {QUESTIONS_FILE}. Run `questions` first.")
    usable = {c.chunk_id: c for c in _chunks(args.public_only)}
    emb = get_embeddings()

    def embed(texts):
        out = []
        for i in range(0, len(texts), BATCH):
            out += emb.embed_documents(texts[i:i + BATCH])
            print(f"\r  embedded {len(out)}/{len(texts)}", end="", flush=True)
        print()
        return out

    # Negatives are drawn from every usable chunk, not only the ones with questions.
    pair_rows, query_rows, dropped = build_pairs(rows, usable, embed)
    print(f"Dropped {dropped} questions that were near-copies of a question about another chunk.")
    write_jsonl(pair_rows, PAIRS_FILE)
    write_jsonl(query_rows, QUERIES_FILE)
    split = Counter(r["split"] for r in pair_rows)
    print(f"Wrote {len(pair_rows)} embedding pairs ({split['train']} train, {split['dev']} dev) to {PAIRS_FILE}")
    print(f"Wrote {len(query_rows)} query pairs to {QUERIES_FILE}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="step", required=True)
    q = sub.add_parser("questions")
    q.add_argument("--limit", type=int)
    q.add_argument("--public-only", action="store_true", help="only sources with reuse policy 'ingest'")
    q.add_argument("--restart", action="store_true", help="keep the earlier file as a .bak and start again")
    p = sub.add_parser("pairs")
    p.add_argument("--public-only", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    quiet_library_logs()
    {"questions": questions, "pairs": pairs}[args.step](args)


if __name__ == "__main__":
    main()
