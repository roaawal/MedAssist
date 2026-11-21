"""Generate Model B's routing data (Phase 5).

    python scripts/ft_routing.py messages --per-group 5   # trial: 5 messages per situation (about 40 calls)
    python scripts/ft_routing.py label                    # label what is there (3 calls per message), then report
    python scripts/ft_routing.py messages                 # the rest: about 665 messages in total; resumes
    python scripts/ft_routing.py label                    # labels only the new ones
    python scripts/ft_routing.py report                   # the counts and disagreements again, no calls

Needs the chat model and the embedding model (AZURE_OPENAI_* in .env); no database. Messages that copy the routing
test set (data/eval/routing.jsonl) are dropped before labelling. Output in data/finetuning/ (not tracked by git).
"""
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medassist.evals import ROUTING_FILE  # noqa: E402
from medassist.finetune import ROUTING_LABELS_FILE, ROUTING_MESSAGES_FILE  # noqa: E402
from medassist.finetune.routing import (  # noqa: E402
    drop_copies, prompt_sha, read_jsonl, recheck_file, run_labels, run_messages, summary,
)
from medassist.observability import quiet_library_logs  # noqa: E402


def messages(args) -> None:
    from medassist.llm import get_chat_model

    print(f"Writing messages to {ROUTING_MESSAGES_FILE} (keeps what is there)…")
    n = run_messages(get_chat_model(temperature=0.9), ROUTING_MESSAGES_FILE, args.per_group,
                     on_progress=lambda g, have, want: print(f"\r  {g:<28} {have}/{want}   ", end="", flush=True))
    print(f"\nAdded {n} messages (x3 languages). Run `label` next.")


def label(args) -> None:
    from medassist.llm import get_chat_model, get_embeddings

    items = read_jsonl(ROUTING_MESSAGES_FILE)
    if not items:
        sys.exit(f"No messages in {ROUTING_MESSAGES_FILE}. Run `messages` first.")
    test = [r["text"] for r in read_jsonl(ROUTING_FILE)]
    emb = get_embeddings()
    kept, why = drop_copies(items, test, lambda texts: [v for i in range(0, len(texts), 256)
                                                        for v in emb.embed_documents(texts[i:i + 256])])
    print(f"{len(items)} messages; dropped {why['test_copy']} too close to the routing test set and "
          f"{why['duplicate']} near-duplicates; {len(kept)} to label.")
    if args.limit:
        kept = kept[:args.limit]
    n = run_labels(get_chat_model(temperature=0), kept, ROUTING_LABELS_FILE,
                   on_progress=lambda i, total: print(f"\r  labelled {i}/{total}", end="", flush=True))
    print(f"\nAdded {n} labelled rows to {ROUTING_LABELS_FILE}.")
    report(args)


def report(args) -> None:
    if not read_jsonl(ROUTING_LABELS_FILE):
        sys.exit("No labels yet. Run `label` first.")
    changed = recheck_file(ROUTING_LABELS_FILE)  # the situations' allowed routes may have changed; no model calls
    if changed:
        print(f"Re-checked against the current situations: {changed} rows changed.")
    rows = read_jsonl(ROUTING_LABELS_FILE)
    s = summary(rows)
    print(f"\n{s['rows']} rows: " + ", ".join(f"{k} {v}" for k, v in sorted(s["langs"].items())))
    print("Routes the labeller chose: " + ", ".join(f"{k} {v}" for k, v in s["routes"].most_common()))
    print(f"Emergency situations NOT labelled emergency: {s['missed_emergencies']}   "
          f"(blocked by the content filter, kept as emergency: {s['content_filter']})")
    print(f"Extra emergencies (labelled emergency where the situation did not expect one; kept): {s['over_warn']}")
    print("\nAgreement with the situation, per group:")
    for group, c in s["by_group"].items():
        total = c["agree"] + c["disagree"]
        print(f"  {group:<28} {c['agree']}/{total}" + ("" if not c["disagree"] else "   <- review"))
    stale = sum(1 for r in rows if r.get("prompt_sha") != prompt_sha())
    if stale:
        print(f"\n{stale} rows were labelled with an older triage prompt; label them again before training.")
    wrong = [r for r in rows if not r["agree"]]
    if wrong:
        print(f"\nFirst {min(args.show, len(wrong))} of {len(wrong)} disagreements (expected -> labelled):")
        for r in wrong[:args.show]:
            print(f"  {r['id']:<34} {'/'.join(r['routes'])} -> {r['label']['route']}   {r['text'][:90]}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="step", required=True)
    m = sub.add_parser("messages")
    m.add_argument("--per-group", type=int, help="a trial: at most this many messages per situation")
    lab = sub.add_parser("label")
    lab.add_argument("--limit", type=int, help="label at most this many messages")
    for p in (lab, sub.add_parser("report")):
        p.add_argument("--show", type=int, default=20, help="how many disagreements to print")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Arabic text in the report
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    quiet_library_logs()
    {"messages": messages, "label": label, "report": report}[args.step](args)


if __name__ == "__main__":
    main()
