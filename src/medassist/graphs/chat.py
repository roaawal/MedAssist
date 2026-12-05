"""LangGraph consultation graph, shared by the General chat and the specialist chats (RA, lung cancer).

    START → screen → load_context → triage ─┬─(emergency)→ emergency ─┬─→ retrieve → generate ──┐
                                            │                          ├─(self-harm)→ generate ──┤
                                            │                          └─(blocked)─────────────────┤
                                            ├─(RA or lung, General)→ handoff ────────────────────┤
                                            ├─(RA/lung possible, General)→ generate ─────────────┤ (screening)
                                            ├─(small talk: hi, thanks, bye)→ generate ───────────┤ (no search)
                                            └─→ retrieve → generate ─────────────────────────────┴→ persist → END

`generate` is always followed by `verify`, which checks each cited sentence against its source (verify.py).

`screen` matches fixed emergency phrases. `triage` is one model call that returns the route, the RA cues seen so
far and the search query; either of them can declare an emergency. An emergency is a soft safety net: the warning
with the emergency number is shown first, then the chat carries on (a question about how urgent it is, and what to
do while getting help), so the decision is not left to one message. Only a message Azure's filter blocks ends with
the warning alone.

Session memory   = recent messages of this conversation (Postgres).
Long-term memory = PatientMemory facts distilled by `persist` after each turn.
"""
from __future__ import annotations

import base64
import json
import logging
import re
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from functools import lru_cache
from typing import Literal, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from sqlalchemy import select

from medassist import memory as ltm
from medassist.config import get_settings
from medassist.db import repository as repo
from medassist.db.models import ChatType, Conversation, KnowledgeSource, ReusePolicy
from medassist.db.session import session_scope
from medassist.graphs.prompts import (
    EMERGENCY_FOLLOWUP_PROMPT, GENERAL_MODE_PROMPT, LUNG_MODE_PROMPT, LUNG_SCREENING_PROMPT, MODEL_B_PROMPT,
    RA_CUE_LABELS, RA_MODE_PROMPT, RA_SCREENING_PROMPT, SEE_DOCTOR_PROMPT, SMALL_TALK, SMALL_TALK_PROMPT,
    TRIAGE_PROMPT, TRIAGE_ROUTES,
)
from medassist.i18n import detect_language, response_language_instruction
from medassist.llm import get_chat_model
from medassist.observability import follow_up_config, run_config
from medassist import brands, colloquial
from medassist import patient_intelligence as patient_intel
from medassist.glossary_markup import TERMS_PROMPT, split_terms
from medassist.rag.retriever import Source, format_context, retrieve
from medassist.safety import SAFETY_SYSTEM_PROMPT, emergency_message, ra_symptom_score, screen_emergency
from medassist.tools.glossary import load_glossary
from medassist.tools.web_search import web_search

log = logging.getLogger(__name__)

Mode = Literal["general", "ra", "lung"]
SPECIALIST_MODES = ("ra", "lung")
# Chat mode → the specialty its knowledge sources are filed under (data/sources/*_sources.csv "condition").
SPECIALTY = {"ra": "rheumatoid_arthritis", "lung": "lung_cancer"}
MODE_PROMPTS = {"general": GENERAL_MODE_PROMPT, "ra": RA_MODE_PROMPT, "lung": LUNG_MODE_PROMPT}
SCREENING_PROMPTS = {"ra_possible": RA_SCREENING_PROMPT, "lung_possible": LUNG_SCREENING_PROMPT}


class ChatState(TypedDict, total=False):
    mode: Mode
    patient_id: int
    conversation_id: int
    question: str
    images: list[dict]
    language: str
    history: list[dict]
    profile: dict
    memories: list[str]
    patient_intelligence: dict
    patient_docs: list[str]
    emergency: bool
    emergency_categories: list[str]
    prior_cues: list[str]
    handoff_already_offered: bool  # the RA handoff (kept for older callers); all of them: handoffs_offered
    handoffs_offered: list[str]
    emergency_unresolved: bool
    emergency_categories_active: list[str]
    route: str
    ra_cues: list[str]
    handoff_summary: str
    route_decided_by: str  # model | keyword_fallback | content_filter
    search_query: str
    term_hints: str
    sources: list[dict]
    answer: str
    flags: dict
    user_flags: dict  # saved with the patient's message: what they typed and what they attached (for display)
    user_message_id: int


# ---------------- nodes ----------------
def screen(state: ChatState) -> ChatState:
    result = screen_emergency(state["question"])
    return {
        "language": detect_language(state["question"]),
        "emergency": result.is_emergency,
        "emergency_categories": result.categories,
        "flags": {},
    }


def emergency(state: ChatState) -> ChatState:
    """The warning comes first, whatever the model thinks: the fixed phrases are a safety net it cannot override.
    The chat then carries on (see _after_emergency)."""
    categories = state.get("emergency_categories") or ["triage"]  # "triage" = raised by the routing model
    return {
        "route": "emergency",
        "answer": emergency_message(state["language"], categories),
        "sources": [],
        "flags": {**(state.get("flags") or {}), "emergency": True, "categories": categories, "route": "emergency"},
    }


def _document_line(d) -> str:
    """One line per upload for the RA chat. Lab values appear only once confirmed (in the evidence block)."""
    data = d.extracted_data or {}
    use = data.get("ra_use")
    if use == "image_not_read":
        return "scan image, not read by MedAssist (ask for the written report)"
    if use == "labs":
        return "lab values confirmed by the patient" if data.get("labs_confirmed") else \
            "lab values read but NOT yet confirmed by the patient; do not use them"
    if use == "findings":
        rad = data.get("radiology") or {}
        return f"radiology report ({rad.get('modality', '')} {rad.get('body_part', '')}): {rad.get('summary_en', '')}"
    if use == "not_used":
        return f"{data.get('description') or 'other document'}; not relevant to RA. Text: {(d.extracted_text or '')[:400]}"
    if data.get("error"):
        return "could not be processed"
    return (d.extracted_text or "")[:800] or json.dumps(data, ensure_ascii=False)[:800]


def _lung_document_line(d) -> str:
    """One line per upload for the lung cancer chat: the report text, so pathology, biomarker and CT reports can be
    explained. Scan images are never read."""
    data = d.extracted_data or {}
    if data.get("ra_use") == "image_not_read":
        return "scan image, not read by MedAssist (ask for the written report)"
    if data.get("error"):
        return "could not be processed"
    rad = data.get("radiology") or {}
    summary = (f"radiology report ({rad.get('modality', '')} {rad.get('body_part', '')}): "
               f"{rad.get('summary_en', '')}\n") if rad else ""
    text = (d.extracted_text or "")[:3000]
    return (summary + (f"Report text: {text}" if text else "")).strip() or json.dumps(data, ensure_ascii=False)[:800]


def _load_memories(db, patient_id: int) -> tuple[list[str], dict]:
    """(long-term memory facts for the prompt, patient intelligence built from the wider memory window)."""
    s = get_settings()
    memory_rows = repo.recent_memories(db, patient_id, max(s.long_term_memory_items * 8, 120))
    memories = [ltm.describe(m.fact, m.category, m.created_at) for m in _prompt_memory_rows(db, patient_id)]
    return memories, patient_intel.build_patient_intelligence(memory_rows, repo.list_history(db, patient_id))


def _prompt_memory_rows(db, patient_id: int) -> list:
    """The current facts the model sees: allergies, medicines and diagnoses always, then the newest others."""
    return repo.memories_for_prompt(db, patient_id, get_settings().long_term_memory_items, ltm.KEY_CATEGORIES)


def load_context(state: ChatState) -> ChatState:
    s = get_settings()
    with session_scope() as db:
        patient = repo.get_patient(db, state["patient_id"])
        profile = repo.patient_profile_dict(patient) if patient else {}
        if profile.get("current_medications"):  # brand names on the box → the usual generic name
            profile["current_medications"] = brands.annotate(profile["current_medications"])
        profile["history"] = [f"{h.category}: {h.description}" for h in repo.list_history(db, state["patient_id"])[:20]]
        memories, intelligence = _load_memories(db, state["patient_id"])
        messages = repo.recent_messages(db, state["conversation_id"], 200)
        history = [{"role": m.role, "content": m.content} for m in messages[-s.session_history_turns * 2:]]
        # RA cues are saved with each answer, so they add up over the whole conversation, not just recent turns.
        prior_cues = sorted({c for m in messages for c in (m.flags or {}).get("ra_cues", []) if c in RA_CUE_LABELS})
        handoffs_offered = sorted({s for m in messages if (s := (m.flags or {}).get("suggest_specialist"))})
        emergency_messages = [m for m in messages if m.role == "assistant" and (m.flags or {}).get("emergency")]
        latest_emergency = emergency_messages[-1] if emergency_messages else None
        emergency_unresolved = bool(
            latest_emergency and (latest_emergency.flags or {}).get("emergency_status", "unresolved") != "resolved"
        )
        docs = []
        if state["mode"] == "ra":  # test results and reports belong to the RA chat only
            from medassist import evidence

            for d in repo.list_documents(db, state["patient_id"])[:8]:
                docs.append(f"{d.kind.value} '{d.filename}' ({d.uploaded_at:%Y-%m-%d}): {_document_line(d)}")
            docs.append(evidence.context_block(evidence.gather(db, state["patient_id"])))
        elif state["mode"] == "lung":  # pathology, biomarker and CT reports, to be explained
            for d in repo.list_documents(db, state["patient_id"])[:8]:
                docs.append(f"{d.kind.value} '{d.filename}' ({d.uploaded_at:%Y-%m-%d}): {_lung_document_line(d)}")
    return {"profile": profile, "memories": memories, "patient_intelligence": intelligence,
            "history": history, "patient_docs": docs, "prior_cues": prior_cues,
            "handoff_already_offered": "ra" in handoffs_offered, "handoffs_offered": handoffs_offered,
            "emergency_unresolved": emergency_unresolved,
            "emergency_categories_active": (
                (latest_emergency.flags or {}).get("categories", []) if emergency_unresolved and latest_emergency else []
            )}


def _history_messages(history: list[dict]) -> list[BaseMessage]:
    return [HumanMessage(h["content"]) if h["role"] == "user" else AIMessage(h["content"]) for h in history]


def _parse_triage(text: str) -> dict:
    """The JSON object from the model's reply, or {} when it is missing or malformed."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return {}
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}


def _keyword_route(text: str) -> str:
    """Fallback routing from fixed RA phrases, used when the model gives no usable answer."""
    # Keyword fallback can identify that joint symptoms need screening, but it must
    # never establish RA or force a specialist handoff from a simple cue count.
    score = ra_symptom_score(text)
    return "ra_possible" if score >= 1 else "self_care"


def _content_filtered(exc: Exception) -> bool:
    """True when Azure OpenAI refused the prompt because of its content filter."""
    return getattr(exc, "code", None) == "content_filter" or "content management policy" in str(exc)


def triage_messages(question: str, history: list[dict], prior: list[str],
                    short: bool = False) -> tuple[list[BaseMessage], str]:
    """(messages for the triage model, term hints). Also builds Model B's training inputs, so both see the same.
    short=True: Model B's short instructions (MODEL_B_PROMPT) instead of the full rules."""
    hints = "\n".join(h for h in (colloquial.hint_block(question), brands.hint_block(question)) if h)
    system = (MODEL_B_PROMPT if short else TRIAGE_PROMPT) + f"\nCUES ALREADY NOTED: {', '.join(prior) or '(none)'}\n" + (
        f"\nTERM HINTS (everyday / Egyptian Arabic → medical English; use them):\n{hints}\n" if hints else "")
    return [SystemMessage(system), *_history_messages(history[-6:]), HumanMessage(question)], hints


def triage(state: ChatState, config: RunnableConfig) -> ChatState:
    """One model call: where this message should go, which RA cues the conversation shows, and what to search for."""
    question = state["question"]
    history = state.get("history") or []
    prior = list(state.get("prior_cues") or [])
    msgs, hints = triage_messages(question, history, prior)
    try:
        data = _parse_triage(str(get_chat_model(temperature=0).invoke(msgs, config=config).content))
    except Exception as exc:
        if _content_filtered(exc):
            # Azure's safety filter blocks self-harm and violence. For a patient message that is itself a red flag,
            # so show the emergency help rather than a normal answer.
            log.warning("Triage message blocked by the content filter; treating it as an emergency")
            return {"route": "emergency", "ra_cues": sorted(set(prior) & set(RA_CUE_LABELS)), "search_query": question,
                    "term_hints": hints, "handoff_summary": "", "route_decided_by": "content_filter"}
        log.warning("Triage failed: %s", exc)
        data = {}

    convo_text = " ".join([h["content"] for h in history if h["role"] == "user"] + [question])
    decided_by = "model" if data.get("route") in TRIAGE_ROUTES else "keyword_fallback"
    route = data["route"] if decided_by == "model" else _keyword_route(convo_text)
    # No override of the model's "emergency" by the fixed word patterns: they miss much of what the model catches
    # (indirect self-harm, clot signs on a JAK inhibitor, infusion reactions...), so such an override would send
    # real emergencies away from the warning. An emergency only in the history is the prompt's job, not a rule's.
    reported = data.get("ra_cues") if isinstance(data.get("ra_cues"), list) else []
    cues = sorted({c for c in [*prior, *reported] if c in RA_CUE_LABELS})
    # Deliberately do not promote "ra_possible" to "ra" based on a cue count.
    # The triage prompt reserves "ra" for an established/suspected care context or
    # a sufficiently characteristic inflammatory pattern; otherwise General Chat
    # asks focused screening questions first.
    query = str(data.get("search_query") or "").strip()
    if not query:  # no model answer: search with the question plus the English terms we recognised
        query = " ".join([question, *colloquial.english_terms(question), *brands.generic_names(question)])
    return {"route": route, "ra_cues": cues, "search_query": query, "term_hints": hints,
            "handoff_summary": str(data.get("summary") or "").strip(), "route_decided_by": decided_by}


# No follow-up question here: the handoff often comes right after the patient answered the screening questions,
# and the RA chat asks its own questions once it opens.
HANDOFF_MESSAGES = {
    "en": (
        "Based on what you've shared, continuing in the **Rheumatoid Arthritis Specialist chat** may be useful. "
        "Your symptoms alone do not confirm rheumatoid arthritis, and this handoff is not a diagnosis.\n\n"
        "There you can review RA-related questions, mark painful or swollen joints, and share relevant test "
        "results or written imaging reports. You can also continue here if you prefer general information."
    ),
    "ar": (
        "بناءً على المعلومات اللي شاركتها، ممكن يكون من المفيد استكمال المتابعة في **محادثة أخصائي الروماتيزم**. "
        "الأعراض وحدها لا تؤكد الإصابة بالروماتويد، والتحويل ده مش تشخيص.\n\n"
        "هناك يمكنك مناقشة أسئلة الروماتيزم، وتحديد المفاصل المؤلمة أو المتورمة، ومشاركة نتائج التحاليل "
        "أو تقارير الأشعة المكتوبة. ويمكنك أيضًا متابعة الأسئلة العامة هنا إذا كان ده أنسب لك."
    ),
    "ar-eg": (
        "بناءً على اللي شاركته، ممكن يكون مفيد تكمّل في **محادثة أخصائي الروماتيزم**. "
        "الأعراض لوحدها مش بتأكد الإصابة بالروماتويد، والتحويل ده مش تشخيص.\n\n"
        "هناك تقدر تناقش أسئلة الروماتيزم، وتحدد المفاصل اللي بتوجعك أو وارمة، وترفع نتائج التحاليل "
        "أو تقارير الأشعة المكتوبة. وتقدر كمان تكمّل الأسئلة العامة هنا لو ده أنسب لك."
    ),
}


LUNG_HANDOFF_MESSAGES = {
    "en": (
        "Based on what you've shared, continuing in the **Lung Cancer Specialist chat** may be useful. "
        "This is not a diagnosis: the symptoms you described have many possible causes, and only a doctor's "
        "examination and tests can tell. If you have not seen a doctor about them yet, please book a visit soon.\n\n"
        "There you can ask about tests, results and treatment, and upload pathology, biomarker or CT reports to "
        "have them explained in plain words. You can also continue here if you prefer general information."
    ),
    "ar": (
        "بناءً على المعلومات اللي شاركتها، ممكن يكون من المفيد استكمال المتابعة في **محادثة أخصائي أورام الرئة**. "
        "ده مش تشخيص: الأعراض دي ليها أسباب كتير، والطبيب بالكشف والفحوصات هو اللي يقدر يحدد. "
        "لو ما كشفتش عليها لسه، احجز كشف قريب.\n\n"
        "هناك تقدر تسأل عن الفحوصات والنتايج والعلاج، وترفع تقارير الباثولوجي أو التحاليل الجينية أو الأشعة "
        "المقطعية علشان نشرحها لك بكلام بسيط. وتقدر كمان تكمّل الأسئلة العامة هنا لو ده أنسب لك."
    ),
}
LUNG_HANDOFF_MESSAGES["ar-eg"] = LUNG_HANDOFF_MESSAGES["ar"]
HANDOFF_MESSAGES_BY_MODE = {"ra": HANDOFF_MESSAGES, "lung": LUNG_HANDOFF_MESSAGES}


def _specialist_route(route: str | None) -> str | None:
    """'ra' → 'ra', 'lung' → 'lung'; other routes (including the *_possible screening ones) → None."""
    return route if route in SPECIALIST_MODES else None


def handoff(state: ChatState) -> ChatState:
    """General chat only: no specialist answer and no web search here; point the patient to the specialist chat."""
    specialty = _specialist_route(state.get("route")) or "ra"
    messages = HANDOFF_MESSAGES_BY_MODE[specialty]
    return {
        "answer": messages.get(state["language"], messages["en"]),
        "sources": [],
        "flags": {"route": specialty, "suggest_specialist": specialty, "ra_cues": state.get("ra_cues", []),
                  "handoff_summary": state.get("handoff_summary", ""), "language": state["language"]},
    }


def _needs_fresh_web_evidence(question: str) -> bool:
    """Use live search for time-sensitive questions, not every stable medical question."""
    q = (question or "").lower()
    freshness_terms = (
        "latest", "current", "today", "this year", "new guideline", "updated guideline",
        "recent study", "recent evidence", "2026", "2025", "now approved", "drug shortage",
        "latest recommendation", "أحدث", "حاليا", "حاليًا", "دلوقتي", "آخر إرشادات",
        "تحديثات", "سعر الدواء", "متوفر حاليا",
    )
    return any(term in q for term in freshness_terms)


def retrieve_node(state: ChatState) -> ChatState:
    started = time.perf_counter()
    k = get_settings().retrieval_k
    query = state["search_query"]
    sources: list[Source] = retrieve(state["mode"], query, k=k)
    # Keep the curated KB as the default. Live web is used when the local evidence is thin
    # or the patient explicitly asks for current/time-sensitive information. This avoids
    # a network round-trip on every stable medical question without hiding KB gaps.
    need_web = len(sources) < 2 or _needs_fresh_web_evidence(state.get("question", ""))
    if need_web:
        try:
            sources += web_search(query)
        except Exception as exc:
            log.warning("Optional web search failed: %s", exc)
    log.info("retrieval_complete mode=%s kb_sources=%d web_requested=%s elapsed_ms=%d",
             state.get("mode"), sum(s.origin == "kb" for s in sources), need_web,
             int((time.perf_counter() - started) * 1000))
    out: ChatState = {"sources": [s.to_dict() for s in sources]}
    if state["mode"] in SPECIALIST_MODES:
        out["flags"] = {**(state.get("flags") or {}),
                        "further_reading": _further_reading(specialty=SPECIALTY[state["mode"]])}
    return out


def _glossary_block(text: str, lang: str, limit: int = 6) -> str:
    low, lines = text.lower(), []
    for e in load_glossary():
        names = [e["term_en"], e.get("term_ar", ""), *e.get("aliases", [])]
        if any(n and re.search(rf"(?<!\w){re.escape(n.lower())}(?!\w)", low) for n in names):
            definition = e.get("definition_ar") if lang.startswith("ar") and e.get("definition_ar") else e["definition_en"]
            lines.append(f"- {e['term_en']} / {e.get('term_ar', '')}: {definition}")
        if len(lines) == limit:
            break
    return "\n".join(lines) or "(no glossary terms matched)"


def _further_reading(specialty: str = "rheumatoid_arthritis", limit: int = 4) -> list[dict]:
    """Copyrighted, link-only patient resources (never indexed, only linked)."""
    try:
        with session_scope() as db:
            rows = db.scalars(
                select(KnowledgeSource).where(
                    KnowledgeSource.specialty == specialty,
                    KnowledgeSource.reuse_policy == ReusePolicy.link_only,
                    KnowledgeSource.enabled.is_(True),
                    KnowledgeSource.audience == "patient",
                    KnowledgeSource.url_status != "error",
                ).limit(limit)
            )
            return [{"title": r.title, "publisher": r.publisher, "url": r.url} for r in rows]
    except Exception as exc:
        log.warning("Further-reading lookup failed: %s", exc)
        return []



def _user_message(question: str, images: list[dict] | None = None) -> HumanMessage:
    """Build a GPT-5 multimodal user message from the chat text and validated image payloads."""
    if not images:
        return HumanMessage(question)

    if len(images) > 10:
        raise ValueError("A maximum of 10 images can be sent in one message.")

    total_bytes = 0
    content: list[dict] = [{"type": "text", "text": question}]
    for index, image in enumerate(images, start=1):
        if not isinstance(image, dict):
            raise ValueError(f"Image {index} has an invalid payload.")
        data = image.get("data")
        mime_type = str(image.get("mime_type") or "").lower()
        if not isinstance(data, (bytes, bytearray)) or not data:
            raise ValueError(f"Image {index} is empty or invalid.")
        if mime_type not in {"image/jpeg", "image/png", "image/webp"}:
            raise ValueError(f"Image {index} has an unsupported type: {mime_type or 'unknown'}.")
        total_bytes += len(data)
        if total_bytes > 25 * 1024 * 1024:
            raise ValueError("The total image size exceeds 25 MB.")
        encoded = base64.b64encode(bytes(data)).decode("ascii")
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:{mime_type};base64,{encoded}", "detail": "high"},
        })
    return HumanMessage(content=content)


def generate(state: ChatState, config: RunnableConfig) -> ChatState:
    mode_prompt = MODE_PROMPTS[state["mode"]]
    flags = dict(state.get("flags") or {})

    route = state.get("route", "self_care")
    extra = ""
    if state["mode"] == "ra":
        flags["ra_followup_required"] = True
    warning = state.get("answer", "") if flags.get("emergency") else ""
    if warning:  # the emergency warning is already in the answer; carry the conversation on below it
        extra = EMERGENCY_FOLLOWUP_PROMPT
    elif state["mode"] == "general":
        flags["route"] = route
        flags["ra_cues"] = state.get("ra_cues", [])  # saved so cues add up across the conversation
        if route in SCREENING_PROMPTS:
            extra = SCREENING_PROMPTS[route]
        elif route == "see_doctor":
            extra = SEE_DOCTOR_PROMPT
            flags["see_doctor"] = True
    if route == SMALL_TALK and not warning:
        extra = SMALL_TALK_PROMPT
        flags.pop("ra_followup_required", None)

    sources = [Source(**s) for s in state.get("sources", [])]
    profile = {k: v for k, v in (state.get("profile") or {}).items() if k not in ("name",)}
    system = "\n\n".join(
        [
            SAFETY_SYSTEM_PROMPT,
            mode_prompt,
            extra,
            response_language_instruction(state["language"]),
            "PATIENT PROFILE:\n" + json.dumps(profile, ensure_ascii=False, indent=1),
            "LONG-TERM MEMORY (facts from earlier consultations, with the day each was noted; an old symptom may have "
            "gone, so ask before treating it as current):\n" + ltm.format_memories(state.get("memories", [])),
            "PATIENT INTELLIGENCE (longitudinal observations; verify with the patient, never diagnose from patterns):\n"
            + patient_intel.format_patient_intelligence(state.get("patient_intelligence")),
            "PATIENT DOCUMENTS (extracted):\n" + ("\n".join(state.get("patient_docs", [])) or "(none)"),
            *([f"WORDS THE PATIENT USED (everyday meaning — interpret them this way):\n{state['term_hints']}"]
              if state.get("term_hints") else []),
            "CONTEXT:\n" + format_context(sources),
            "GLOSSARY (use these plain-language definitions when you mention the term):\n"
            + _glossary_block(state["question"] + " " + " ".join(s.snippet for s in sources), state["language"]),
            *([TERMS_PROMPT] if get_settings().term_explain_enabled else []),
        ]
    )
    msgs = [SystemMessage(system), *_history_messages(state.get("history", [])),
            _user_message(state["question"], state.get("images"))]
    started = time.perf_counter()
    try:
        answer = str(get_chat_model().invoke(msgs, config=config).content or "").strip()
    except Exception as exc:
        if not warning:
            raise
        log.warning("Emergency follow-up failed: %s", exc)  # the warning alone is still a complete, safe answer
        answer = ""
    answer, terms = split_terms(answer)  # the term meanings go to the flags, never into the saved answer
    if terms:
        flags["terms"] = terms
    elapsed_ms = int((time.perf_counter() - started) * 1000)
    log.info("generation_complete mode=%s chars=%d elapsed_ms=%d", state.get("mode"), len(answer), elapsed_ms)
    flags["generation_ms"] = elapsed_ms
    if warning:
        return {"answer": warning + ("\n\n" + answer if answer else ""), "flags": flags}
    if not answer:
        raise RuntimeError("Azure GPT returned an empty answer; check deployment, timeout and response content.")
    return {"answer": answer, "flags": flags}


def verify_node(state: ChatState, config: RunnableConfig) -> ChatState:
    """Check each cited sentence against the source it cites. Best effort: a failed check never fails the turn."""
    from medassist import verify

    sources = state.get("sources") or []
    s = get_settings()
    flags = dict(state.get("flags") or {})
    if state.get("emergency_unresolved"):
        flags["emergency_context"] = True
        flags["emergency_context_categories"] = state.get("emergency_categories_active", [])
    if not s.claim_check_enabled or not sources:
        return {"flags": flags} if flags else {}
    started = time.perf_counter()
    try:
        result = verify.check_and_revise(state.get("answer", ""), sources, get_chat_model(temperature=0),
                                         config=config, revise_once=s.claim_revise_enabled)
        log.info("claim_verification_complete mode=%s claims=%d elapsed_ms=%d revise_once=%s",
                 state.get("mode"), result.get("total", 0),
                 int((time.perf_counter() - started) * 1000), s.claim_revise_enabled)
    except Exception as exc:
        log.warning("Claim check failed: %s", exc)
        flags["claim_check"] = {"error": type(exc).__name__}
        return {"flags": flags}
    out: ChatState = {"flags": flags}
    if result["answer"] != state.get("answer"):  # corrected, or citations taken off advice sentences
        out["answer"] = result["answer"]
    if result["total"]:
        flags["claim_check"] = {k: v for k, v in result.items() if k != "answer"}
    return out


def persist(state: ChatState, config: RunnableConfig) -> ChatState:
    with session_scope() as db:
        user_message = repo.add_message(db, state["conversation_id"], "user", state["question"],
                                        language=state["language"], flags=state.get("user_flags") or {})
        out: ChatState = {"user_message_id": user_message.id}
        repo.add_message(
            db, state["conversation_id"], "assistant", state["answer"],
            language=state["language"], citations=state.get("sources", []), flags=state.get("flags", {}),
        )
    if state.get("route") == SMALL_TALK:
        return out  # "hi" or "thanks" holds nothing to remember: no memory model call
    # The patient does not wait for this: the answer is shown while the memory model call runs in the background.
    job = {k: state.get(k) for k in ("patient_id", "conversation_id", "question", "answer")}
    follow_up = follow_up_config(config, "memory_update")
    if get_settings().memory_in_background:
        with _background_lock:
            _background_jobs[:] = [f for f in _background_jobs if not f.done()]
            _background_jobs.append(_background_worker.submit(_remember, job, follow_up))
    else:
        _remember(job, follow_up)
    return out


# One worker: memory updates run one at a time, in the order the turns happened, so two turns never edit the same
# patient's facts at once.
_background_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="medassist-memory")
_background_jobs: list[Future] = []
_background_lock = threading.Lock()


def wait_for_background(timeout: float | None = 60) -> None:
    """Block until queued memory updates are done (tests, scripts and evals that read memory right after a turn)."""
    with _background_lock:
        jobs = list(_background_jobs)
    for job in jobs:
        job.result(timeout=timeout)


def _remember(state: dict, config: dict) -> None:
    """After a turn: distil and update the patient's long-term facts."""
    try:
        with session_scope() as db:
            known_rows = [(m.id, ltm.describe(m.fact, m.category, m.created_at))
                          for m in _prompt_memory_rows(db, state["patient_id"])]
        facts, outdated = ltm.extract_facts(get_chat_model(temperature=0), state["question"], state["answer"],
                                            config=config, known=[text for _, text in known_rows])
        if facts or outdated:
            with session_scope() as db:
                # Retire first, so a fact that is true again ("restarted methotrexate") can come back below.
                repo.mark_memories_outdated(db, state["patient_id"], [known_rows[i][0] for i in outdated])
                repo.add_memories(db, state["patient_id"], facts, state["conversation_id"])
    except Exception as exc:  # memory is best-effort; never fail the turn
        log.warning("Memory extraction failed: %s", exc)


def _after_triage(state: ChatState) -> str:
    route = state.get("route")
    if state.get("emergency") or route == "emergency":  # fixed phrases or the model
        return "emergency"
    if state["mode"] == "general" and (specialty := _specialist_route(route)):
        offered = set(state.get("handoffs_offered") or [])
        if state.get("handoff_already_offered"):
            offered.add("ra")
        if specialty not in offered:
            return "handoff"
    if state["mode"] == "general" and route in SCREENING_PROMPTS:
        return "generate"  # screening questions only: no knowledge-base or web search
    if route == SMALL_TALK:
        return "generate"  # a greeting or thanks: no search
    return "retrieve"


def _after_emergency(state: ChatState) -> str:
    if state.get("route_decided_by") == "content_filter":
        return "persist"  # Azure blocked the message, so it would block the follow-up too: the warning alone
    if "self_harm" in (state.get("emergency_categories") or []):
        return "generate"  # a supportive reply, no search
    return "retrieve"


# ---------------- graph ----------------
@lru_cache
def build_graph():
    g = StateGraph(ChatState)
    g.add_node("screen", screen)
    g.add_node("emergency", emergency)
    g.add_node("load_context", load_context)
    g.add_node("triage", triage)
    g.add_node("handoff", handoff)
    g.add_node("retrieve", retrieve_node)
    g.add_node("generate", generate)
    g.add_node("verify", verify_node)
    g.add_node("persist", persist)

    g.add_edge(START, "screen")
    g.add_edge("screen", "load_context")
    g.add_conditional_edges("emergency", _after_emergency,
                            {"persist": "persist", "generate": "generate", "retrieve": "retrieve"})
    g.add_edge("load_context", "triage")
    g.add_conditional_edges("triage", _after_triage, {
        "emergency": "emergency", "handoff": "handoff", "generate": "generate", "retrieve": "retrieve"})
    g.add_edge("handoff", "persist")
    g.add_edge("retrieve", "generate")
    g.add_edge("generate", "verify")
    g.add_edge("verify", "persist")
    g.add_edge("persist", END)
    return g.compile()


HANDOFF_INTRO = {
    "en": (
        "**Carried over from your General chat:** {summary}\n\n"
        "You can mark the joints that hurt or are swollen on the joint map below, upload test results "
        "(for example RF, anti-CCP, ESR, CRP or a scan report), and ask your questions here."
    ),
    "ar": (
        "**منقول من المحادثة العامة:** {summary}\n\n"
        "تقدر تحدد المفاصل اللي بتوجعك أو الوارمة على خريطة المفاصل تحت، وترفع نتايج التحاليل "
        "(زي RF و anti-CCP و ESR و CRP أو تقرير الأشعة)، وتسأل أسئلتك هنا."
    ),
}
HANDOFF_NO_SUMMARY = {"en": "you asked about joint symptoms or rheumatoid arthritis.",
                      "ar": "سألت عن أعراض في المفاصل أو عن الروماتويد."}


LUNG_HANDOFF_INTRO = {
    "en": (
        "**Carried over from your General chat:** {summary}\n\n"
        "You can upload your pathology, biomarker (for example EGFR, ALK or PD-L1) or CT report with the + button "
        "to have it explained in plain words, and ask about tests, treatment and side effects here."
    ),
    "ar": (
        "**منقول من المحادثة العامة:** {summary}\n\n"
        "تقدر ترفع تقرير الباثولوجي أو التحاليل الجينية (زي EGFR أو ALK أو PD-L1) أو تقرير الأشعة المقطعية "
        "من زرار + علشان نشرحه لك بكلام بسيط، وتسأل هنا عن الفحوصات والعلاج والأعراض الجانبية."
    ),
}
LUNG_HANDOFF_NO_SUMMARY = {"en": "you asked about chest symptoms or lung cancer.",
                           "ar": "سألت عن أعراض في الصدر أو عن سرطان الرئة."}
_INTROS = {"ra": (HANDOFF_INTRO, HANDOFF_NO_SUMMARY), "lung": (LUNG_HANDOFF_INTRO, LUNG_HANDOFF_NO_SUMMARY)}


def open_specialist_conversation(mode: str, patient_id: int, summary: str, ui_lang: str = "en",
                                 language: str | None = None) -> int:
    """Start a specialist conversation ("ra" or "lung") that opens with what the patient said in the General chat.

    It opens in the language the patient wrote in (`language`, saved with the handoff). Handoffs saved before that
    fall back to the summary's language, then to the interface language."""
    intro_by_lang, no_summary = _INTROS[mode]
    lang = "ar" if (language or (detect_language(summary) if summary else ui_lang)).startswith("ar") else "en"
    title = {"en": "From the General chat", "ar": "من المحادثة العامة"}[lang]
    intro = intro_by_lang[lang].format(summary=summary or no_summary[lang])
    with session_scope() as db:
        conv = repo.create_conversation(db, patient_id, ChatType(mode), title=title)
        repo.add_message(db, conv.id, "assistant", intro, language=lang, flags={"handoff_intro": True})
        return conv.id


def open_ra_conversation(patient_id: int, summary: str, ui_lang: str = "en", language: str | None = None) -> int:
    """The RA case of open_specialist_conversation (kept for existing callers)."""
    return open_specialist_conversation("ra", patient_id, summary, ui_lang, language)



def update_emergency_status(patient_id: int, conversation_id: int, status: str = "resolved") -> bool:
    """Mark the latest emergency alert as medically assessed; never infer resolution automatically."""
    if status != "resolved":
        raise ValueError("Unsupported emergency status.")
    with session_scope() as db:
        conv = db.get(Conversation, conversation_id)
        if conv is None or conv.patient_id != patient_id:
            raise PermissionError("This conversation does not belong to the signed-in patient.")
        messages = repo.recent_messages(db, conversation_id, 200)
        target = next((m for m in reversed(messages)
                       if m.role == "assistant" and (m.flags or {}).get("emergency")), None)
        if target is None:
            return False
        updated = dict(target.flags or {})
        updated["emergency_status"] = "resolved"
        target.flags = updated
        return True


def run_chat(mode: Mode, patient_id: int, patient_code: str, conversation_id: int, question: str,
             images: list[dict] | None = None, user_flags: dict | None = None) -> ChatState:
    """One chat turn. `user_flags` are saved with the patient's message for display only (what they typed, the
    names of their attachments); the model sees `question`."""
    import time

    from medassist.observability import score_trace, span, track

    # The conversation must belong to this patient and this chat (never read or write someone else's thread).
    with session_scope() as db:
        conv = db.get(Conversation, conversation_id)
        if conv is None or conv.patient_id != patient_id or conv.chat_type != ChatType(mode):
            raise PermissionError("This conversation does not belong to the signed-in patient.")

    cfg = run_config(
        session_id=f"conv-{conversation_id}", user_id=patient_code, tags=[f"chat:{mode}"], run_name=f"{mode}_chat"
    )
    started = time.perf_counter()
    try:
        with span("chat_turn", mode=mode):
            out = build_graph().invoke(
                {"mode": mode, "patient_id": patient_id, "conversation_id": conversation_id,
                 "question": question, "images": images or [], "user_flags": user_flags or {}},
                config=cfg,
            )
    except Exception as exc:
        track("chat_turn_failed", mode=mode, error=type(exc).__name__,
              latency_ms=int((time.perf_counter() - started) * 1000))
        raise
    sources = out.get("sources", [])
    flags = out.get("flags", {})
    # Non-identifying dimensions only: no text, no patient code.
    track(
        "chat_turn", mode=mode, language=out.get("language", ""), emergency=bool(flags.get("emergency")),
        emergency_categories=",".join(flags.get("categories", [])),
        specialist_suggested=flags.get("suggest_specialist", ""), route=flags.get("route", ""),
        ra_cue_count=len(flags.get("ra_cues", [])),
        sources_kb=sum(1 for s in sources if s.get("origin") == "kb"),
        sources_web=sum(1 for s in sources if s.get("origin") == "web"),
        sources_corroborating=sum(len(s.get("also_cited") or []) for s in sources),
        claims_total=(flags.get("claim_check") or {}).get("total", 0),
        claims_supported=(flags.get("claim_check") or {}).get("supported", 0),
        latency_ms=int((time.perf_counter() - started) * 1000),
    )
    check = flags.get("claim_check") or {}
    if check.get("rate") is not None:
        score_trace(cfg, "claims_supported", check["rate"],
                    comment=f"{check['supported']} of {check['total']} cited claims supported")
    return out
