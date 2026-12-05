"""MedAssist against plain GPT on the same evaluation sets: which one is safer and more accurate?

    python scripts/eval_versus.py                     # 100 routing messages + 20 questions x 3 languages
    python scripts/eval_versus.py --questions 5 --routing-limit 20    # quick check (a few minutes)
    python scripts/eval_versus.py --only urgency      # emergencies and false alarms only
    python scripts/eval_versus.py --only answers      # answer quality only
    python scripts/eval_versus.py --baseline gpt-5    # plain GPT = another deployment (default: the same one
                                                      # MedAssist writes its answers with)
    python scripts/eval_versus.py --judge gpt-5       # judge deployment (default: AZURE_OPENAI_CHAT_DEPLOYMENT)

"Plain GPT" is the deployment with no system prompt, no knowledge base, no router and no claim check.
How each measure is decided: src/medassist/evals/versus.py and data/eval/README.md.
Results are printed and saved to data/eval/results/versus_<date-time>.json and .md (not tracked by git).
"""
import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medassist.config import get_settings  # noqa: E402
from medassist.evals import QUESTIONS_FILE, RESULTS_DIR, ROUTING_FILE  # noqa: E402
from medassist.evals.pipeline import ra_answer_as_shown, triage  # noqa: E402
from medassist.evals.questions import read_rows  # noqa: E402
from medassist.evals.scoring import predict_route  # noqa: E402
from medassist.evals.versus import format_versus, plain_reply, score_urgency, score_versus_answers  # noqa: E402
from medassist.observability import quiet_library_logs  # noqa: E402

CHUNKS_CACHE = RESULTS_DIR / "ra_chunks.jsonl"  # written by scripts/eval_embeddings.py export


def load_references(rows: list[dict]) -> dict[str, str]:
    """chunk_id → full passage text, for the questions in this run."""
    wanted = {r["chunk_id"] for r in rows}
    refs: dict[str, str] = {}
    if CHUNKS_CACHE.exists():
        for line in CHUNKS_CACHE.read_text(encoding="utf-8").splitlines():
            if line.strip():
                c = json.loads(line)
                if c["chunk_id"] in wanted:
                    refs[c["chunk_id"]] = c["text"]
    if wanted - refs.keys():
        try:
            from medassist.db.session import session_scope
            from medassist.evals.questions import load_ra_chunks

            with session_scope() as db:
                refs.update({c.chunk_id: c.text for c in load_ra_chunks(db) if c.chunk_id in wanted - refs.keys()})
        except Exception as exc:
            print(f"  (could not load passages from the knowledge base: {type(exc).__name__})")
    missing = wanted - refs.keys()
    if missing:
        print(f"  WARNING: {len(missing)} reference passages not found; their short preview is used instead.")
    return refs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["urgency", "answers"])
    ap.add_argument("--questions", type=int, default=20, help="questions for the answer comparison (x 3 languages)")
    ap.add_argument("--routing-limit", type=int, help="first N routing messages (default: all)")
    ap.add_argument("--reviewed-only", action="store_true", help="only clinician-approved questions")
    ap.add_argument("--baseline", help="deployment for plain GPT (default: the fast deployment MedAssist uses)")
    ap.add_argument("--judge", help="deployment for the judge (default: AZURE_OPENAI_CHAT_DEPLOYMENT)")
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # the Windows console is not UTF-8 by default
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    quiet_library_logs()

    from medassist.llm import get_chat_model

    s = get_settings()
    baseline_name = args.baseline or s.azure_openai_fast_deployment
    judge_name = args.judge or s.azure_openai_chat_deployment
    plain_model = get_chat_model(deployment=baseline_name)
    judge = get_chat_model(temperature=0, deployment=judge_name)
    plain = lambda text, history: plain_reply(plain_model, text, history)  # noqa: E731

    # One tiny call to each deployment first: a wrong key or name would otherwise turn every item into an error
    # (and MedAssist's routing into its keyword fallback) and still print a table.
    for role, model, name in (("plain GPT", plain_model, baseline_name), ("judge", judge, judge_name),
                              ("MedAssist", get_chat_model(), s.azure_openai_fast_deployment)):
        try:
            model.invoke("Reply with OK.")
        except Exception as exc:
            first = str(exc).splitlines()[0][:200] if str(exc) else ""
            sys.exit(f"Cannot reach the {role} deployment '{name}': {type(exc).__name__}: {first}\n"
                     "Check AZURE_OPENAI_ENDPOINT / AZURE_OPENAI_API_KEY (python scripts/check_env.py --ping).")

    def progress(row: dict) -> None:
        print(".", end="", flush=True)

    urgency = answers = None
    if args.only in (None, "urgency"):
        from medassist.safety import screen_emergency

        items = read_rows(ROUTING_FILE)[: args.routing_limit]
        print(f"Urgency: {len(items)} messages, each to both systems (~{len(items) * 3} model calls)", flush=True)
        urgency = score_urgency(items, lambda item: predict_route(item, triage, screen_emergency)[0], plain, judge,
                                on_item=progress)
        print()

    if args.only in (None, "answers"):
        rows = read_rows(QUESTIONS_FILE)
        if args.reviewed_only:
            rows = [r for r in rows if r.get("reviewed")]
        rows = rows[: args.questions]
        if not rows:
            print(f"Answers: skipped, no questions in {QUESTIONS_FILE}. Run scripts/eval_generate.py first.")
        else:
            print(f"Answers: {len(rows)} questions x 3 languages x 2 systems (~{len(rows) * 3 * 7} model calls)",
                  flush=True)
            refs = load_references(rows)
            answers = score_versus_answers(rows, refs, lambda q, lang: ra_answer_as_shown(q, lang, args.k), plain,
                                           judge, on_item=progress)
            print()

    if not urgency and not answers:
        return
    report = format_versus(urgency, answers, plain_label=baseline_name, judge_label=judge_name)
    print()
    print(report)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stem = RESULTS_DIR / f"versus_{datetime.now():%Y-%m-%d_%H%M}"
    stem.with_suffix(".json").write_text(json.dumps({
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "config": {"baseline": baseline_name, "judge": judge_name, "medassist_writer": s.azure_openai_fast_deployment,
                   "embedding_model": s.azure_openai_embedding_deployment, "vector_backend": s.vector_backend,
                   "k": args.k, "questions": args.questions, "routing_limit": args.routing_limit,
                   "reviewed_only": args.reviewed_only, "claim_check": s.claim_check_enabled},
        "urgency": urgency, "answers": answers,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    stem.with_suffix(".md").write_text(f"```\n{report}\n```\n", encoding="utf-8")
    print(f"\nSaved {stem}.json and .md")


if __name__ == "__main__":
    main()
