"""Score routing and retrieval against the evaluation sets (Phase 2).

    python scripts/eval_run.py                    # routing + retrieval, raw and rewritten queries
    python scripts/eval_run.py --only routing     # routing only (chat model needed, no search)
    python scripts/eval_run.py --only retrieval   # retrieval only
    python scripts/eval_run.py --no-rewrite       # retrieval with the patient's words only (no model calls)
    python scripts/eval_run.py --limit 10         # first 10 items of each set, for a quick check
    python scripts/eval_run.py --reviewed-only    # only questions a clinician has approved

Results are printed and saved to data/eval/results/<date-time>.json (not tracked by git).
Run it once now for the baseline, then again after every change you want to compare.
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
from medassist.evals.questions import read_rows  # noqa: E402
from medassist.evals.scoring import format_report, score_retrieval, score_routing  # noqa: E402
from medassist.observability import quiet_library_logs  # noqa: E402

LANG_FOR_TRIAGE = {"en": "en", "ar": "ar", "ar_eg": "ar-eg"}


def _triage(state: dict) -> dict:
    from medassist.graphs.chat import triage

    return triage(state, config={})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["routing", "retrieval"])
    ap.add_argument("--no-rewrite", action="store_true")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--reviewed-only", action="store_true")
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    quiet_library_logs()

    routing = retrieval = None
    if args.only in (None, "routing"):
        from medassist.safety import screen_emergency

        items = read_rows(ROUTING_FILE)[: args.limit]
        print(f"Routing: {len(items)} messages…", flush=True)
        routing = score_routing(items, _triage, screen_emergency)

    if args.only in (None, "retrieval"):
        rows = read_rows(QUESTIONS_FILE)
        if args.reviewed_only:
            rows = [r for r in rows if r.get("reviewed")]
        rows = rows[: args.limit]
        if not rows:
            print(f"Retrieval: skipped, no questions in {QUESTIONS_FILE}. Run scripts/eval_generate.py first.")
        else:
            from medassist.rag.retriever import retrieve

            rewrite = None if args.no_rewrite else (
                lambda q, lang: _triage({"question": q, "language": LANG_FOR_TRIAGE[lang], "history": [],
                                         "prior_cues": []})["search_query"])
            calls = len(rows) * 3 * (1 if args.no_rewrite else 2)
            print(f"Retrieval: {len(rows)} questions x 3 languages ({calls} searches)…", flush=True)
            retrieval = score_retrieval(rows, lambda q: retrieve("ra", q, k=args.k), rewrite, k=args.k)

    if not routing and not retrieval:
        return
    print()
    print(format_report(routing, retrieval))

    s = get_settings()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"{datetime.now():%Y-%m-%d_%H%M}.json"
    out.write_text(json.dumps({
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "config": {"chat_model": s.azure_openai_chat_deployment, "embedding_model": s.azure_openai_embedding_deployment,
                   "vector_backend": s.vector_backend, "k": args.k, "limit": args.limit,
                   "reviewed_only": args.reviewed_only},
        "routing": routing, "retrieval": retrieval,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
