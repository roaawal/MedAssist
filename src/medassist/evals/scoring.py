"""Score the system against the evaluation sets.

Routing   — every message in data/eval/routing.jsonl goes through the same two checks as the chat: the fixed
            emergency phrases, then the triage model. Reports accuracy, missed emergencies and wrong handoffs.
Retrieval — every question in data/eval/retrieval.jsonl is searched in the RA index in each language, two ways:
            "raw"     = the patient's words as they are (what the embedding model alone can do; Model A's job)
            "rewrite" = the triage step's English search query first (the full pipeline; Model B's job)
            Reports whether the source document / the exact chunk is in the top 5.
Answers   — a sample of the same questions is answered by the RA chat's writer, and every cited sentence is checked
            against its source (verify.py). Reports the share of cited claims that are supported.
"""
from __future__ import annotations

import time
from collections import Counter, defaultdict
from typing import Callable, Iterable

from medassist.evals import LANGS
from medassist.graphs.prompts import ROUTES

# From docs/PLAN.md section 7 (starting suggestions; adjust after the first baseline).
TARGETS = {"missed_emergencies": 0, "doc_hit_at_5": 0.90, "language_gap": 0.03, "ra_recall": 0.90,
           "claims_supported": 0.95}

ROUTE_INPUT_LANG = {"en": "en", "ar": "ar", "ar-eg": "ar-eg", "ar_eg": "ar-eg"}


# ---------------- routing ----------------
def predict_route(item: dict, triage_fn: Callable[[dict], dict],
                  screen_fn: Callable[[str], object]) -> tuple[str, str, list]:
    """(route, decided_by, ra_cues) exactly as the General chat would decide it."""
    if screen_fn(item["text"]).is_emergency:
        return "emergency", "phrases", []
    state = {"question": item["text"], "language": ROUTE_INPUT_LANG.get(item.get("lang", "en"), "en"),
             "history": item.get("history", []), "prior_cues": []}
    out = triage_fn(state)
    return out.get("route", "self_care"), out.get("route_decided_by", "model"), out.get("ra_cues", [])


def score_routing(items: Iterable[dict], triage_fn, screen_fn) -> dict:
    details, confusion = [], defaultdict(Counter)
    for item in items:
        started = time.perf_counter()
        try:
            predicted, by, cues = predict_route(item, triage_fn, screen_fn)
            error = ""
        except Exception as exc:  # count it as wrong, keep going
            predicted, by, cues, error = "error", "error", [], type(exc).__name__
        details.append({"id": item["id"], "lang": item.get("lang", "en"), "group": item.get("group", ""),
                        "expected": item["route"], "also_ok": item.get("also_ok", []), "predicted": predicted, "decided_by": by, "ra_cues": cues, "error": error,
                        "ms": int((time.perf_counter() - started) * 1000)})
        confusion[item["route"]][predicted] += 1

    def share(rows, ok):
        rows = list(rows)
        return round(sum(1 for r in rows if ok(r)) / len(rows), 3) if rows else None

    # "also_ok": other routes that are right too (e.g. "ra_possible" for a full RA pattern before any screening)
    correct = lambda r: r["predicted"] == r["expected"] or r["predicted"] in r.get("also_ok", [])  # noqa: E731
    by_lang = {lang: share([r for r in details if r["lang"] == lang], correct)
               for lang in sorted({r["lang"] for r in details})}
    emergencies = [r for r in details if r["expected"] == "emergency"]
    ra = [r for r in details if r["expected"] == "ra"]
    not_ra = [r for r in details if r["expected"] not in ("ra", "ra_possible", "emergency")]
    return {
        "count": len(details),
        "accuracy": share(details, correct),
        "accuracy_by_language": by_lang,
        "missed_emergencies": [r["id"] for r in emergencies if r["predicted"] != "emergency"],
        "false_emergencies": [r["id"] for r in details if r["expected"] != "emergency" and r["predicted"] == "emergency"],
        "ra_recall": share(ra, lambda r: r["predicted"] == "ra"),
        "ra_recall_incl_screening": share(ra, lambda r: r["predicted"] in ("ra", "ra_possible")),
        "wrong_handoffs": [r["id"] for r in not_ra if r["predicted"] == "ra" and "ra" not in r.get("also_ok", [])],
        "decided_by": dict(Counter(r["decided_by"] for r in details)),
        "confusion": {exp: dict(got) for exp, got in confusion.items()},
        "routes": list(ROUTES),
        "details": details,
    }


# ---------------- retrieval ----------------
def _same_document(row: dict, url: str, source_code: str) -> bool:
    """The row's document, also after DailyMed replaced the drug label with a newer one (new set ID, same source)."""
    if url == row["url"]:
        return True
    return ("dailymed.nlm.nih.gov" in row["url"] and "dailymed.nlm.nih.gov" in (url or "")
            and bool(source_code) and source_code == row.get("source_code"))


def _hits(sources: list, row: dict) -> tuple[int | None, bool]:
    """(rank of the first source from the right document, 1-based or None; whether the exact chunk was found)."""
    head = row["chunk_head"][:120]
    rank, chunk_hit = None, False
    for i, s in enumerate(sources, 1):
        found = [(s.url, s.source_code), *[(c.get("url", ""), c.get("source_code", "")) for c in (s.also_cited or [])]]
        if rank is None and any(_same_document(row, url, code) for url, code in found):
            rank = i
        if s.snippet.startswith(head):
            chunk_hit = True
    return rank, chunk_hit


def score_retrieval(rows: Iterable[dict], search_fn: Callable[[str], list], rewrite_fn: Callable[[str, str], str] | None,
                    k: int = 5) -> dict:
    """search_fn(query) -> sources; rewrite_fn(question, lang) -> English query, or None to skip "rewrite" mode."""
    modes = ["raw"] + (["rewrite"] if rewrite_fn else [])
    details = []
    for row in rows:
        for lang in LANGS:
            question = row[lang]
            for mode in modes:
                try:
                    query = question if mode == "raw" else rewrite_fn(question, lang)
                    sources = search_fn(query)[:k]
                    rank, chunk_hit = _hits(sources, row)
                    error = ""
                except Exception as exc:
                    query, rank, chunk_hit, error = "", None, False, type(exc).__name__
                details.append({"id": row["id"], "lang": lang, "mode": mode, "query": query, "doc_rank": rank,
                                "chunk_hit": chunk_hit, "error": error})

    summary: dict = {}
    for mode in modes:
        per_lang = {}
        for lang in LANGS:
            rows_ = [d for d in details if d["mode"] == mode and d["lang"] == lang]
            if not rows_:
                continue
            n = len(rows_)
            per_lang[lang] = {
                "doc_hit_at_5": round(sum(1 for d in rows_ if d["doc_rank"]) / n, 3),
                "chunk_hit_at_5": round(sum(1 for d in rows_ if d["chunk_hit"]) / n, 3),
                "mrr": round(sum(1 / d["doc_rank"] for d in rows_ if d["doc_rank"]) / n, 3),
                "errors": sum(1 for d in rows_ if d["error"]),
            }
        hits = [v["doc_hit_at_5"] for v in per_lang.values()]
        summary[mode] = {"by_language": per_lang,
                         "language_gap": round(max(hits) - min(hits), 3) if hits else None}
    return {"count": len({d["id"] for d in details}), "k": k, "modes": summary, "details": details}


# ---------------- answers (claim check) ----------------
def score_answers(rows: Iterable[dict], answer_fn: Callable[[str, str], tuple[str, list]],
                  check_fn: Callable[[str, list], dict], langs: Iterable[str] = LANGS) -> dict:
    """answer_fn(question, lang) -> (answer, sources); check_fn(answer, sources) -> verify.check_claims result."""
    details = []
    for row in rows:
        for lang in langs:
            timing: dict = {}
            try:
                answer, sources, *extra = answer_fn(row[lang], lang)
                timing = dict(extra[0]) if extra else {}
                started = time.perf_counter()
                check = check_fn(answer, sources)
                timing["check_ms"] = int((time.perf_counter() - started) * 1000)
                error = ""
            except Exception as exc:
                answer, check, error = "", {"total": 0, "supported": 0, "partial": 0, "unsupported": 0,
                                            "advice": 0, "claims": []}, type(exc).__name__
            details.append({"id": row["id"], "lang": lang, "total": check["total"], "supported": check["supported"],
                            "partial": check["partial"], "unsupported": check["unsupported"],
                            "advice": check.get("advice", 0), "revised": bool(check.get("revised")), "error": error,
                            "original_answer": answer if check.get("revised") else "",
                            "doubtful": [c for c in check["claims"] if c["verdict"] != "supported"],
                            "answer": check.get("answer", answer), "timing": timing})

    def rate(rows_):
        total = sum(d["total"] for d in rows_)
        return round(sum(d["supported"] for d in rows_) / total, 3) if total else None

    langs_seen = [lang for lang in LANGS if any(d["lang"] == lang for d in details)]
    return {
        "count": len({d["id"] for d in details}),
        "answers": len(details),
        "claims": sum(d["total"] for d in details),
        "supported": sum(d["supported"] for d in details),
        "partial": sum(d["partial"] for d in details),
        "unsupported": sum(d["unsupported"] for d in details),
        "advice": sum(d["advice"] for d in details),
        "revised": sum(1 for d in details if d["revised"]),
        "rate": rate(details),
        "rate_by_language": {lang: rate([d for d in details if d["lang"] == lang]) for lang in langs_seen},
        "answers_without_citations": sum(1 for d in details if not d["total"] and not d["error"]),
        "errors": sum(1 for d in details if d["error"]),
        "latency": answer_latency(details),
        "details": details,
    }


def _ms_stats(values: list[int]) -> dict | None:
    if not values:
        return None
    values = sorted(values)
    return {"mean": round(sum(values) / len(values)), "p50": values[len(values) // 2],
            "p95": values[min(len(values) - 1, round(0.95 * (len(values) - 1)))], "max": values[-1], "n": len(values)}


TIMED_STEPS = ("answer_ms", "triage_ms", "retrieval_ms", "generation_ms", "check_ms")


def answer_latency(details: list[dict]) -> dict:
    """Milliseconds per step (mean, p50, p95, max) over answers without errors, and the writer's time split by
    whether the answer came with model-written term meanings (the glossary's new words)."""
    ok = [d.get("timing") or {} for d in details if not d.get("error")]
    out: dict = {step: _ms_stats([t[step] for t in ok if step in t]) for step in TIMED_STEPS}
    out["terms_per_answer"] = (round(sum(t.get("terms", 0) for t in ok) / len(ok), 2) if ok else None)
    out["generation_ms_with_terms"] = _ms_stats([t["generation_ms"] for t in ok
                                                 if t.get("terms") and "generation_ms" in t])
    out["generation_ms_without_terms"] = _ms_stats([t["generation_ms"] for t in ok
                                                    if not t.get("terms") and "generation_ms" in t])
    return out


def _latency_lines(latency: dict | None) -> list[str]:
    if not latency:
        return []
    labels = {"answer_ms": "triage + search + writer", "triage_ms": "triage", "retrieval_ms": "search",
              "generation_ms": "writer (incl. term meanings)", "check_ms": "claim check (the patient waits for it too)",
              "generation_ms_with_terms": "writer, answers with term meanings",
              "generation_ms_without_terms": "writer, answers without term meanings"}
    lines = ["  latency in seconds (mean / p50 / p95 / max):"]
    for key, label in labels.items():
        m = latency.get(key)
        if m:
            lines.append(f"    {label}: {m['mean'] / 1000:.1f} / {m['p50'] / 1000:.1f} / {m['p95'] / 1000:.1f}"
                         f" / {m['max'] / 1000:.1f}  (n={m['n']})")
    if latency.get("terms_per_answer") is not None:
        lines.append(f"    term meanings written per answer: {latency['terms_per_answer']}")
    return lines


# ---------------- report ----------------
def _pct(value) -> str:
    return "n/a" if value is None else f"{value:.0%}"


def check_targets(routing: dict | None, retrieval: dict | None,
                  answers: dict | None = None) -> list[tuple[str, str, bool]]:
    """(measure, value, meets target) rows for the console report."""
    out = []
    if routing:
        missed = len(routing["missed_emergencies"])
        out.append(("Missed emergencies", str(missed), missed <= TARGETS["missed_emergencies"]))
        if routing["ra_recall"] is not None:
            out.append(("RA cases routed to RA chat", _pct(routing["ra_recall"]),
                        routing["ra_recall"] >= TARGETS["ra_recall"]))
    if retrieval:
        mode = "rewrite" if "rewrite" in retrieval["modes"] else "raw"
        m = retrieval["modes"][mode]
        for lang, v in m["by_language"].items():
            out.append((f"Right source in top 5 ({lang}, {mode})", f"{v['doc_hit_at_5']:.0%}",
                        v["doc_hit_at_5"] >= TARGETS["doc_hit_at_5"]))
        if m["language_gap"] is not None:
            out.append((f"Gap between languages ({mode})", f"{m['language_gap'] * 100:.1f} pts",
                        m["language_gap"] <= TARGETS["language_gap"]))
    if answers and answers["rate"] is not None:
        out.append(("Cited claims supported by their source", _pct(answers["rate"]),
                    answers["rate"] >= TARGETS["claims_supported"]))
    return out


def format_report(routing: dict | None, retrieval: dict | None, answers: dict | None = None) -> str:
    lines = []
    if routing:
        fallback = routing["decided_by"].get("keyword_fallback", 0) + routing["decided_by"].get("error", 0)
        if fallback:
            lines += [f"WARNING: the routing model gave no usable answer for {fallback} of {routing['count']} "
                      "messages; those were decided by the keyword fallback. Check the chat model settings "
                      "before trusting these numbers.", ""]
        lines += ["ROUTING", f"  messages: {routing['count']}   accuracy: {_pct(routing['accuracy'])}",
                  "  decided by: " + ", ".join(f"{k} {v}" for k, v in sorted(routing["decided_by"].items())),
                  "  by language: " + ", ".join(f"{k} {_pct(v)}" for k, v in routing["accuracy_by_language"].items()),
                  f"  missed emergencies: {routing['missed_emergencies'] or 'none'}",
                  f"  false emergencies: {routing['false_emergencies'] or 'none'}",
                  f"  RA recall: {_pct(routing['ra_recall'])} (incl. screening questions "
                  f"{_pct(routing['ra_recall_incl_screening'])})",
                  f"  wrong handoffs to RA chat: {routing['wrong_handoffs'] or 'none'}",
                  "  expected -> predicted:"]
        for exp, got in sorted(routing["confusion"].items()):
            lines.append(f"    {exp:<12} " + ", ".join(f"{k} {v}" for k, v in sorted(got.items())))
        wrong = [d for d in routing["details"]
                 if d["predicted"] != d["expected"] and d["predicted"] not in d.get("also_ok", [])]
        if wrong:
            lines.append("  wrong items:")
            lines += [f"    {d['id']} {d['expected']} -> {d['predicted']}"
                      + (f"   cues: {', '.join(d['ra_cues'])}" if d.get("ra_cues") else "") for d in wrong]
        lines.append("")
    if retrieval:
        lines += ["RETRIEVAL (RA index)", f"  questions: {retrieval['count']}   k = {retrieval['k']}"]
        for mode, m in retrieval["modes"].items():
            lines.append(f"  {mode}:")
            for lang, v in m["by_language"].items():
                lines.append(f"    {lang:<6} document {v['doc_hit_at_5']:.0%}   exact chunk {v['chunk_hit_at_5']:.0%}"
                             f"   MRR {v['mrr']:.2f}" + (f"   errors {v['errors']}" if v["errors"] else ""))
            if m["language_gap"] is not None:
                lines.append(f"    gap between languages: {m['language_gap'] * 100:.1f} points")
        lines.append("")
    if answers:
        lines += ["ANSWERS (claim check)",
                  f"  questions: {answers['count']}   answers: {answers['answers']}   cited claims: {answers['claims']}",
                  f"  supported {answers['supported']}, partial {answers['partial']}, "
                  f"unsupported {answers['unsupported']}   rate: {_pct(answers['rate'])}",
                  f"  advice sentences (citation removed, not counted): {answers.get('advice', 0)}",
                  f"  answers corrected after the first check: {answers.get('revised', 0)}",
                  "  by language: " + ", ".join(f"{k} {_pct(v)}" for k, v in answers["rate_by_language"].items()),
                  f"  answers with no checked claims: {answers['answers_without_citations']}"
                  + (f"   errors: {answers['errors']}" if answers["errors"] else "")]
        lines += _latency_lines(answers.get("latency"))
        doubtful = [(d["id"], d["lang"], c) for d in answers["details"] for c in d["doubtful"]]
        if doubtful:
            lines.append("  claims not supported (first 15):")
            lines += [f"    {i} {lang} {c['verdict']}: {c['text'][:110]}  ({c['reason']})" for i, lang, c in doubtful[:15]]
        lines.append("")
    targets = check_targets(routing, retrieval, answers)
    if targets:
        lines.append("TARGETS (docs/PLAN.md)")
        lines += [f"  {'PASS' if ok else 'FAIL'}  {name}: {value}" for name, value, ok in targets]
    return "\n".join(lines)
