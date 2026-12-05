"""The chat's own steps, run without a patient, for the evaluation scripts (eval_run.py, eval_versus.py)."""
from __future__ import annotations

import time

LANG_FOR_TRIAGE = {"en": "en", "ar": "ar", "ar_eg": "ar-eg"}


def triage(state: dict) -> dict:
    from medassist.graphs.chat import triage as chat_triage

    return chat_triage(state, config={})


def search_query(question: str, lang: str) -> str:
    return triage({"question": question, "language": LANG_FOR_TRIAGE[lang], "history": [],
                   "prior_cues": []})["search_query"]


def ra_answer(question: str, lang: str, k: int) -> tuple[str, list, dict]:
    """The RA chat's search and answer writer for one question, without a patient (no profile, memory or files).
    Also returns how long each step took (ms) and how many term meanings the writer added (the glossary's new words)."""
    from medassist.graphs.chat import generate
    from medassist.rag.retriever import retrieve

    def ms(since: float) -> int:
        return int((time.perf_counter() - since) * 1000)

    language = LANG_FOR_TRIAGE[lang]
    started = step = time.perf_counter()
    query = search_query(question, lang)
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


def ra_answer_as_shown(question: str, lang: str, k: int) -> tuple[str, list]:
    """The answer the patient actually sees: written, then checked against its sources and corrected once if the
    claim check is on (as in the app)."""
    from medassist.config import get_settings

    answer, sources, _ = ra_answer(question, lang, k)
    s = get_settings()
    if s.claim_check_enabled and sources:
        from medassist.verify import check_and_revise

        answer = check_and_revise(answer, sources, revise_once=s.claim_revise_enabled)["answer"]
    return answer, sources
