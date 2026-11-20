"""Build Model B's training file (Phase 5).

    python scripts/ft_model_b.py label-kb --limit 30   # trial: route 30 knowledge-base questions
    python scripts/ft_model_b.py label-kb              # all of them (about 7,800 calls); safe to stop, it resumes
    python scripts/ft_model_b.py build                 # model_b_train.jsonl + model_b_dev.jsonl, no calls

`label-kb` needs the chat model (AZURE_OPENAI_* in .env). `build` needs nothing but the files. Run
`scripts/ft_routing.py label` first for the routing rows. Output in data/finetuning/ (not tracked by git: it holds
knowledge-base text).
"""
import argparse
import logging
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medassist.finetune import (  # noqa: E402
    KB_LABELS_FILE, MODEL_B_DEV_FILE, MODEL_B_TRAIN_FILE, QUERIES_FILE, ROUTING_LABELS_FILE,
)
from medassist.finetune.model_b import build, run_kb_labels, write_jsonl  # noqa: E402
from medassist.finetune.routing import read_jsonl, recheck_file  # noqa: E402
from medassist.observability import quiet_library_logs  # noqa: E402


def label_kb(args) -> None:
    from medassist.llm import get_chat_model

    rows = read_jsonl(QUERIES_FILE)
    if not rows:
        sys.exit(f"No questions in {QUERIES_FILE}. Run `python scripts/ft_generate.py pairs` first.")
    if args.limit:  # a trial spread over the file, not just the first chunk
        step = max(1, len(rows) // args.limit)
        rows = rows[::step][:args.limit]
    n = run_kb_labels(get_chat_model(temperature=0), rows, KB_LABELS_FILE,
                      on_progress=lambda i, total: print(f"\r  labelled {i}/{total}", end="", flush=True))
    print(f"\nAdded {n} rows to {KB_LABELS_FILE}.")
    labels = read_jsonl(KB_LABELS_FILE)
    print(f"{len(labels)} labelled so far. Routes: "
          + ", ".join(f"{k} {v}" for k, v in Counter(r["label"]["route"] for r in labels).most_common()))


def build_files(args) -> None:
    if not read_jsonl(ROUTING_LABELS_FILE):
        sys.exit("No routing labels. Run `python scripts/ft_routing.py label` first.")
    recheck_file(ROUTING_LABELS_FILE)  # against the current situations
    kb = read_jsonl(KB_LABELS_FILE)
    if not kb:
        print("Note: no knowledge-base labels yet (run `label-kb`); building from the routing rows only.")
    train, dev, c = build(read_jsonl(ROUTING_LABELS_FILE), kb)
    write_jsonl(train, MODEL_B_TRAIN_FILE)
    write_jsonl(dev, MODEL_B_DEV_FILE)
    print(f"Train: {c['train']} examples -> {MODEL_B_TRAIN_FILE}")
    print(f"Dev:   {c['dev']} examples -> {MODEL_B_DEV_FILE}")
    print("Train by source:   " + ", ".join(f"{k} {v}" for k, v in c["train_by_kind"].most_common()))
    print("Train by route:    " + ", ".join(f"{k} {v}" for k, v in c["train_routes"].most_common()))
    print("Train by language: " + ", ".join(f"{k} {v}" for k, v in sorted(c["train_langs"].items())))
    if c["left_out"]:
        print("Left out:")
        for why, n in c["left_out"].most_common():
            print(f"  {why}: {n}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="step", required=True)
    lk = sub.add_parser("label-kb")
    lk.add_argument("--limit", type=int, help="a trial: label at most this many questions")
    sub.add_parser("build")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    quiet_library_logs()
    {"label-kb": label_kb, "build": build_files}[args.step](args)


if __name__ == "__main__":
    main()
