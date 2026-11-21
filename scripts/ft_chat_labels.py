"""Label Model B's training data in a Claude chat instead of with gpt-4.1-mini (no Azure, no database).

    python scripts/ft_chat_labels.py export routing        # data/finetuning/chat_batches/routing_001.jsonl, ...
    python scripts/ft_chat_labels.py export kb             # the knowledge-base questions, the same way
    (Claude writes routing_001.answers.jsonl next to each batch, in the chat)
    python scripts/ft_chat_labels.py apply routing         # put every answers file's labels into routing_labels.jsonl
    python scripts/ft_chat_labels.py apply kb

Then `python scripts/ft_routing.py report` and `python scripts/ft_model_b.py build --short` as usual.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medassist.finetune import FT_DIR, KB_LABELS_FILE, ROUTING_LABELS_FILE  # noqa: E402
from medassist.finetune.chat_labels import apply_files, export_batches  # noqa: E402
from medassist.finetune.routing import read_jsonl  # noqa: E402

BATCH_DIR = FT_DIR / "chat_batches"
FILES = {"routing": ROUTING_LABELS_FILE, "kb": KB_LABELS_FILE}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["export", "apply"])
    ap.add_argument("kind", choices=list(FILES))
    ap.add_argument("--size", type=int, default=100, help="messages per batch")
    args = ap.parse_args()
    if args.step == "export":
        old = list(BATCH_DIR.glob(f"{args.kind}_[0-9][0-9][0-9].jsonl"))
        for p in old:  # batches are remade from what is still to do; answers files are kept
            p.unlink()
        paths = export_batches(read_jsonl(FILES[args.kind]), BATCH_DIR, args.kind, args.size)
        print(f"{len(paths)} batches in {BATCH_DIR}" + (f" ({paths[0].name} ... {paths[-1].name})" if paths else ""))
    else:
        answers = sorted(BATCH_DIR.glob(f"{args.kind}_*.answers.jsonl"))
        c = apply_files(FILES[args.kind], answers, args.kind)
        print(f"{len(answers)} answers files: {c['applied']} labels applied, {c['unusable']} unusable, "
              f"{c['unknown_id']} unknown ids; {c['still_to_do']} {args.kind} rows still to label.")


if __name__ == "__main__":
    main()
