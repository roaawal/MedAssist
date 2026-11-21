"""Score routing and retrieval against the evaluation sets (Phase 2).

    python scripts/eval_run.py                    # routing + retrieval, raw and rewritten queries
    python scripts/eval_run.py --only routing     # routing only (chat model needed, no search)
    python scripts/eval_run.py --only retrieval   # retrieval only
    python scripts/eval_run.py --no-rewrite       # retrieval with the patient's words only (no model calls)
    python scripts/eval_run.py --limit 10         # first 10 items of each set, for a quick check
    python scripts/eval_run.py --reviewed-only    # only questions a clinician has approved
    python scripts/eval_run.py --only answers     # claim check: 20 questions x 3 languages answered and checked
    python scripts/eval_run.py --answers 50       # add the claim check to a full run, on 50 questions

Results are printed and saved to data/eval/results/<date-time>.json (not tracked by git).
Run it once now for the baseline, then again after every change you want to compare.
"""
import argparse
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medassist.config import get_settings  # noqa: E402
from medassist.evals import QUESTIONS_FILE, RESULTS_DIR, ROUTING_FILE  # noqa: E402
from medassist.evals.questions import read_rows  # noqa: E402
from medassist.evals.scoring import format_report, score_answers, score_retrieval, score_routing  # noqa: E402
from medassist.observability import quiet_library_logs  # noqa: E402

LANG_FOR_TRIAGE = {"en": "en", "ar": "ar", "ar_eg": "ar-eg"}


def _triage(state: dict) -> dict:
    from medassist.graphs.chat import triage

    return triage(state, config={})


def _answer(question: str, lang: str, k: int) -> tuple[str, list, dict]:
    """The RA chat's search and answer writer for one question, without a patient (no profile, memory or files).
    Also returns how long each step took (ms) and how many term meanings the writer added (the glossary's new words)."""
    from medassist.graphs.chat import generate
    from medassist.rag.retriever import retrieve

    def ms(since: float) -> int:
        return int((time.perf_counter() - since) * 1000)

    language = LANG_FOR_TRIAGE[lang]
    started = step = time.perf_counter()
    query = _triage({"question": question, "language": language, "history": [], "prior_cues": []})["search_query"]
    timing = {"triage_ms": ms(step)}
    step = time.perf_counter()
    sources = [s.to_dict() for s in retrieve("ra", query, k=k)]
    timing["retrieval_ms"] = ms(step)
    state = {"mode": "ra", "question": question, "language": language, "history": [], "profile": {},
             "memories": [], "patient_docs": [], "sources": sources, "flags": {}, "route": "ra"}
    step = time.perf_counter()
    out = generate(state, config={})
    timing["generation_ms"] = ms(step)
    timing["answer_ms"] = ms(started)
    timing["terms"] = len((out.get("flags") or {}).get("terms") or [])
    return out["answer"], sources, timing


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["routing", "retrieval", "answers"])
    ap.add_argument("--answers", type=int, metavar="N",
                    help="questions for the claim check (each answered in 3 languages; 4 model calls per answer)")
    ap.add_argument("--no-rewrite", action="store_true")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--reviewed-only", action="store_true")
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    quiet_library_logs()

    routing = retrieval = answers = None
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

    if args.only == "answers" or (args.answers and args.only is None):
        rows = read_rows(QUESTIONS_FILE)
        if args.reviewed_only:
            rows = [r for r in rows if r.get("reviewed")]
        rows = rows[: args.answers or args.limit or 20]
        if not rows:
            print(f"Answers: skipped, no questions in {QUESTIONS_FILE}. Run scripts/eval_generate.py first.")
        else:
            from medassist.verify import check_and_revise

            print(f"Answers: {len(rows)} questions x 3 languages, each answered and checked "
                  f"(term meanings {'on' if get_settings().term_explain_enabled else 'off'})…", flush=True)
            answers = score_answers(rows, lambda q, lang: _answer(q, lang, args.k),
                                    lambda answer, sources: check_and_revise(
                                        answer, sources, revise_once=get_settings().claim_revise_enabled))

    if not routing and not retrieval and not answers:
        return
    print()
    print(format_report(routing, retrieval, answers))

    s = get_settings()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"{datetime.now():%Y-%m-%d_%H%M}.json"
    out.write_text(json.dumps({
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "config": {"chat_model": s.azure_openai_chat_deployment, "embedding_model": s.azure_openai_embedding_deployment,
                   "vector_backend": s.vector_backend, "k": args.k, "limit": args.limit,
                   "reviewed_only": args.reviewed_only, "term_explain_enabled": s.term_explain_enabled},
        "routing": routing, "retrieval": retrieval, "answers": answers,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
