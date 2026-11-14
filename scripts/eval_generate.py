"""Generate the retrieval test questions from the RA knowledge base (Phase 2).

    python scripts/eval_generate.py                 # 150 questions -> data/eval/retrieval.jsonl
    python scripts/eval_generate.py --count 20      # a quick small set
    python scripts/eval_generate.py --force         # replace an existing file (loses review edits!)

Needs the database with approved RA documents and the chat model (AZURE_OPENAI_* in .env).
Every generated row has "reviewed": false. Have a clinician check the questions, especially the Egyptian
Arabic ones, and set "reviewed": true on rows they approve.
"""
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medassist.db.session import session_scope  # noqa: E402
from medassist.evals import QUESTIONS_FILE  # noqa: E402
from medassist.evals.questions import generate, load_ra_chunks, sample_chunks, write_rows  # noqa: E402
from medassist.llm import get_chat_model  # noqa: E402
from medassist.observability import quiet_library_logs  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=150, help="questions to produce")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=str(QUESTIONS_FILE))
    ap.add_argument("--force", action="store_true", help="overwrite an existing file")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    quiet_library_logs()

    out = Path(args.out)
    if out.exists() and not args.force:
        sys.exit(f"{out} already exists (it may contain clinician edits). Use --force to replace it.")

    with session_scope() as db:
        chunks = load_ra_chunks(db)
    if not chunks:
        sys.exit("No indexed RA chunks found. Approve RA sources on the Knowledge Base page first.")
    docs = len({c.url for c in chunks})
    print(f"{len(chunks)} RA chunks from {docs} documents.")

    # Some chunks turn out unusable, so draw extra candidates.
    candidates = sample_chunks(chunks, int(args.count * 1.5) + 10, seed=args.seed)
    model = get_chat_model(temperature=0.3)
    rows = generate(model, candidates, args.count,
                    on_progress=lambda i, n: print(f"\r  checked {i} chunks, {n} questions", end="", flush=True))
    print()
    write_rows(rows, out)
    print(f"Wrote {len(rows)} questions to {out}. Review them before relying on the scores.")


if __name__ == "__main__":
    main()
