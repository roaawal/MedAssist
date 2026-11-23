"""Build Model B's training file (Phase 5).

    python scripts/ft_model_b.py label-kb --limit 30   # trial: route 30 knowledge-base questions
    python scripts/ft_model_b.py label-kb              # all of them (about 7,800 calls); safe to stop, it resumes
    python scripts/ft_model_b.py build                 # model_b_train.jsonl + model_b_dev.jsonl, no calls
    python scripts/ft_model_b.py build --short         # the same examples with Model B's short instructions
                                                       # -> model_b_short_train.jsonl + model_b_short_dev.jsonl
    python scripts/ft_model_b.py build --short --repeat-routing 3   # patient messages 3 times (second short run)
    python scripts/ft_model_b.py test-file             # the routing test set as Model B input (both versions)
    python scripts/ft_model_b.py score-test REPLIES    # score Model B's test replies from Kaggle like the app:
                                                       # fixed emergency phrases first, then Model B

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
    train, dev, c = build(read_jsonl(ROUTING_LABELS_FILE), kb, short=args.short, repeat_routing=args.repeat_routing)
    train_file, dev_file = MODEL_B_TRAIN_FILE, MODEL_B_DEV_FILE
    if args.short:
        train_file = train_file.with_name("model_b_short_train.jsonl")
        dev_file = dev_file.with_name("model_b_short_dev.jsonl")
    write_jsonl(train, train_file)
    write_jsonl(dev, dev_file)
    print(f"Train: {c['train']} examples -> {train_file}")
    print(f"Dev:   {c['dev']} examples -> {dev_file}")
    print("Train by source:   " + ", ".join(f"{k} {v}" for k, v in c["train_by_kind"].most_common()))
    print("Train by route:    " + ", ".join(f"{k} {v}" for k, v in c["train_routes"].most_common()))
    print("Train by language: " + ", ".join(f"{k} {v}" for k, v in sorted(c["train_langs"].items())))
    if sum(c["relabelled"].values()):
        print("ra_possible -> ra (the teacher's own cues show the full RA pattern): "
              + ", ".join(f"{k} {v}" for k, v in c["relabelled"].items()))
    if sum(c["generic_added"].values()):
        print("Generic name added after a brand in the search query: "
              + ", ".join(f"{k} {v}" for k, v in c["generic_added"].items()))
    if c["left_out"]:
        print("Left out:")
        for why, n in c["left_out"].most_common():
            print(f"  {why}: {n}")


def test_file(args) -> None:
    from medassist.evals import ROUTING_FILE
    from medassist.finetune.model_b import test_examples

    items = read_jsonl(ROUTING_FILE)
    for short, name in ((False, "routing_test.jsonl"), (True, "routing_test_short.jsonl")):
        path = KB_LABELS_FILE.with_name(name)
        write_jsonl(test_examples(items, short), path)
        print(f"{len(items)} test messages -> {path}")


def score_test(args) -> None:
    from medassist.evals import ROUTING_FILE
    from medassist.evals.scoring import format_report, score_routing
    from medassist.finetune.model_b import model_b_route
    from medassist.graphs.chat import _keyword_route
    from medassist.safety import screen_emergency

    items = read_jsonl(ROUTING_FILE)
    replies = {r["id"]: r["reply"] for r in read_jsonl(Path(args.replies))}
    missing = [i["id"] for i in items if i["id"] not in replies]
    if missing:
        sys.exit(f"No reply for {len(missing)} test messages (e.g. {missing[:3]}). Was the right file run?")
    by_text = {i["text"]: i for i in items}

    def triage(state):
        route = model_b_route(replies[by_text[state["question"]]["id"]])
        if route:
            return {"route": route, "route_decided_by": "model"}
        convo = " ".join([h["content"] for h in state["history"] if h["role"] == "user"] + [state["question"]])
        return {"route": _keyword_route(convo), "route_decided_by": "keyword_fallback"}

    print(format_report(score_routing(items, triage, screen_emergency), None))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="step", required=True)
    lk = sub.add_parser("label-kb")
    lk.add_argument("--limit", type=int, help="a trial: label at most this many questions")
    bd = sub.add_parser("build")
    bd.add_argument("--short", action="store_true", help="use Model B's short instructions (MODEL_B_PROMPT)")
    bd.add_argument("--repeat-routing", type=int, default=1,
                    help="put each patient message in the training file this many times (dev unchanged)")
    sub.add_parser("test-file")
    st = sub.add_parser("score-test")
    st.add_argument("replies", help="the test_replies.jsonl file from the Kaggle run")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    quiet_library_logs()
    {"label-kb": label_kb, "build": build_files, "test-file": test_file, "score-test": score_test}[args.step](args)


if __name__ == "__main__":
    main()
