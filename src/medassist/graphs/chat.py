"""LangGraph consultation graph, shared by the General and RA specialist chats.

    START → screen ─┬─(emergency phrase)→ emergency ────────────────────────────────┐
                    └─→ load_context → triage ─┬─(emergency)→ emergency ────────────┤
                                               ├─(RA, General chat)→ handoff ───────┤
                                               ├─(RA possible, General)→ generate ──┤   (screening questions)
                                               └─→ retrieve → generate ─────────────┴→ persist → END

`generate` is always followed by `verify`, which checks each cited sentence against its source (verify.py).

`screen` matches fixed emergency phrases. `triage` is one model call that returns the route, the RA cues seen so
far and the search query; either of them can declare an emergency.

Session memory   = recent messages of this conversation (Postgres).
Long-term memory = PatientMemory facts distilled by `persist` after each turn.
"""
from __future__ import annotations

import base64
import json
import logging
import re
import time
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
    GENERAL_MODE_PROMPT, RA_CUE_LABELS, RA_MODE_PROMPT, RA_SCREENING_PROMPT, ROUTES, SEE_DOCTOR_PROMPT, TRIAGE_PROMPT,
)
from medassist.i18n import detect_language, response_language_instruction
from medassist.llm import get_chat_model
from medassist.observability import run_config
from medassist import colloquial
from medassist import patient_intelligence as patient_intel
from medassist.rag.retriever import Source, format_context, retrieve
from medassist.safety import SAFETY_SYSTEM_PROMPT, emergency_message, ra_symptom_score, screen_emergency
from medassist.tools.glossary import load_glossary
from medassist.tools.web_search import web_search

log = logging.getLogger(__name__)

Mode = Literal["general", "ra"]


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
    handoff_already_offered: bool
    emergency_unresolved: bool
    emergency_categories_active: list[str]
    route: str
    ra_cues: list[str]
    handoff_summary: str
    route_decided_by: str  # model | keyword_fallback | keyword_override
    search_query: str
    term_hints: str
    sources: list[dict]
    answer: str
    flags: dict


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
    categories = state.get("emergency_categories") or ["triage"]  # "triage" = raised by the routing model
    return {
        "answer": emergency_message(state["language"], categories),
        "sources": [],
        "flags": {"emergency": True, "categories": categories, "route": "emergency"},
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


def load_context(state: ChatState) -> ChatState:
    s = get_settings()
    with session_scope() as db:
        patient = repo.get_patient(db, state["patient_id"])
        profile = repo.patient_profile_dict(patient) if patient else {}
        profile["history"] = [f"{h.category}: {h.description}" for h in repo.list_history(db, state["patient_id"])[:20]]
        memory_rows = repo.recent_memories(db, state["patient_id"], max(s.long_term_memory_items * 8, 120))
        memories = [m.fact for m in memory_rows[:s.long_term_memory_items]]
        intelligence = patient_intel.build_patient_intelligence(memory_rows, repo.list_history(db, state["patient_id"]))
        messages = repo.recent_messages(db, state["conversation_id"], 200)
        history = [{"role": m.role, "content": m.content} for m in messages[-s.session_history_turns * 2:]]
        # RA cues are saved with each answer, so they add up over the whole conversation, not just recent turns.
        prior_cues = sorted({c for m in messages for c in (m.flags or {}).get("ra_cues", []) if c in RA_CUE_LABELS})
        handoff_already_offered = any((m.flags or {}).get("suggest_specialist") == "ra" for m in messages)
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
    return {"profile": profile, "memories": memories, "patient_intelligence": intelligence,
            "history": history, "patient_docs": docs, "prior_cues": prior_cues,
            "handoff_already_offered": handoff_already_offered,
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


def triage_messages(question: str, history: list[dict], prior: list[str]) -> tuple[list[BaseMessage], str]:
    """(messages for the triage model, term hints). Also builds Model B's training inputs, so both see the same."""
    hints = colloquial.hint_block(question)
    system = TRIAGE_PROMPT + f"\nCUES ALREADY NOTED: {', '.join(prior) or '(none)'}\n" + (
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
    decided_by = "model" if data.get("route") in ROUTES else "keyword_fallback"
    route = data["route"] if decided_by == "model" else _keyword_route(convo_text)

    # CRITICAL: a previous emergency in conversation history must not force every later turn
    # down the emergency branch. The screen node has already checked the latest user message
    # against the deterministic red-flag patterns. If triage selected emergency only because
    # it saw historical context, route the CURRENT question normally and retain the unresolved
    # emergency as a compact safety reminder in verify_node.
    current_turn_emergency = screen_emergency(question).is_emergency
    if route == "emergency" and not current_turn_emergency:
        route = _keyword_route(question)
        decided_by = "current_turn_guard"

    reported = data.get("ra_cues") if isinstance(data.get("ra_cues"), list) else []
    cues = sorted({c for c in [*prior, *reported] if c in RA_CUE_LABELS})
    # Deliberately do not promote "ra_possible" to "ra" based on a cue count.
    # The triage prompt reserves "ra" for an established/suspected care context or
    # a sufficiently characteristic inflammatory pattern; otherwise General Chat
    # asks focused screening questions first.
    query = str(data.get("search_query") or "").strip()
    if not query:  # no model answer: search with the question plus the English terms we recognised
        query = " ".join([question, *colloquial.english_terms(question)])
    return {"route": route, "ra_cues": cues, "search_query": query, "term_hints": hints,
            "handoff_summary": str(data.get("summary") or "").strip(), "route_decided_by": decided_by}


HANDOFF_MESSAGES = {
    "en": (
        "Based on what you've shared, continuing in the **Rheumatoid Arthritis Specialist chat** may be useful. "
        "Your symptoms alone do not confirm rheumatoid arthritis, and this handoff is not a diagnosis.\n\n"
        "There you can review RA-related questions, mark painful or swollen joints, and share relevant test "
        "results or written imaging reports. You can also continue here if you prefer general information.\n\n"
        "**To guide the next step:** Which joints are currently most troublesome, and how long does morning "
        "stiffness usually last?"
    ),
    "ar": (
        "بناءً على المعلومات اللي شاركتها، ممكن يكون من المفيد استكمال المتابعة في **محادثة أخصائي الروماتيزم**. "
        "الأعراض وحدها لا تؤكد الإصابة بالروماتويد، والتحويل ده مش تشخيص.\n\n"
        "هناك يمكنك مناقشة أسئلة الروماتيزم، وتحديد المفاصل المؤلمة أو المتورمة، ومشاركة نتائج التحاليل "
        "أو تقارير الأشعة المكتوبة. ويمكنك أيضًا متابعة الأسئلة العامة هنا إذا كان ده أنسب لك.\n\n"
        "**علشان نحدد الخطوة الجاية:** أنهي مفاصل مضايقاك حالياً؟ وبيستمر تيبس الصباح قد إيه؟"
    ),
    "ar-eg": (
        "بناءً على اللي شاركته، ممكن يكون مفيد تكمّل في **محادثة أخصائي الروماتيزم**. "
        "الأعراض لوحدها مش بتأكد الإصابة بالروماتويد، والتحويل ده مش تشخيص.\n\n"
        "هناك تقدر تناقش أسئلة الروماتيزم، وتحدد المفاصل اللي بتوجعك أو وارمة، وترفع نتائج التحاليل "
        "أو تقارير الأشعة المكتوبة. وتقدر كمان تكمّل الأسئلة العامة هنا لو ده أنسب لك.\n\n"
        "**علشان نحدد الخطوة الجاية:** أنهي مفاصل مضايقاك حالياً؟ وبيستمر تيبس الصباح قد إيه؟"
    ),
}


def handoff(state: ChatState) -> ChatState:
    """General chat only: no RA answer and no web search here; point the patient to the RA chat."""
    return {
        "answer": HANDOFF_MESSAGES.get(state["language"], HANDOFF_MESSAGES["en"]),
        "sources": [],
        "flags": {"route": "ra", "suggest_specialist": "ra", "ra_cues": state.get("ra_cues", []),
                  "handoff_summary": state.get("handoff_summary", "")},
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
    if state["mode"] == "ra":
        out["flags"] = {**(state.get("flags") or {}), "further_reading": _further_reading()}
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
    mode_prompt = GENERAL_MODE_PROMPT if state["mode"] == "general" else RA_MODE_PROMPT
    flags = dict(state.get("flags") or {})

    route = state.get("route", "self_care")
    extra = ""
    if state["mode"] == "ra":
        flags["ra_followup_required"] = True
    if state["mode"] == "general":
        flags["route"] = route
        flags["ra_cues"] = state.get("ra_cues", [])  # saved so cues add up across the conversation
        if route == "ra_possible":
            extra = RA_SCREENING_PROMPT
        elif route == "see_doctor":
            extra = SEE_DOCTOR_PROMPT
            flags["see_doctor"] = True

    sources = [Source(**s) for s in state.get("sources", [])]
    profile = {k: v for k, v in (state.get("profile") or {}).items() if k not in ("name",)}
    system = "\n\n".join(
        [
            SAFETY_SYSTEM_PROMPT,
            mode_prompt,
            extra,
            response_language_instruction(state["language"]),
            "PATIENT PROFILE:\n" + json.dumps(profile, ensure_ascii=False, indent=1),
            "LONG-TERM MEMORY (facts from earlier consultations):\n" + ltm.format_memories(state.get("memories", [])),
            "PATIENT INTELLIGENCE (longitudinal observations; verify with the patient, never diagnose from patterns):\n"
            + patient_intel.format_patient_intelligence(state.get("patient_intelligence")),
            "PATIENT DOCUMENTS (extracted):\n" + ("\n".join(state.get("patient_docs", [])) or "(none)"),
            *([f"WORDS THE PATIENT USED (everyday meaning — interpret them this way):\n{state['term_hints']}"]
              if state.get("term_hints") else []),
            "CONTEXT:\n" + format_context(sources),
            "GLOSSARY (use these plain-language definitions when you mention the term):\n"
            + _glossary_block(state["question"] + " " + " ".join(s.snippet for s in sources), state["language"]),
        ]
    )
    msgs = [SystemMessage(system), *_history_messages(state.get("history", [])),
            _user_message(state["question"], state.get("images"))]
    started = time.perf_counter()
    answer = str(get_chat_model().invoke(msgs, config=config).content or "").strip()
    elapsed_ms = int((time.perf_counter() - started) * 1000)
    log.info("generation_complete mode=%s chars=%d elapsed_ms=%d", state.get("mode"), len(answer), elapsed_ms)
    if not answer:
        raise RuntimeError("Azure GPT returned an empty answer; check deployment, timeout and response content.")
    flags["generation_ms"] = elapsed_ms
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
        repo.add_message(db, state["conversation_id"], "user", state["question"], language=state["language"])
        repo.add_message(
            db, state["conversation_id"], "assistant", state["answer"],
            language=state["language"], citations=state.get("sources", []), flags=state.get("flags", {}),
        )
    try:
        facts = ltm.extract_facts(get_chat_model(temperature=0), state["question"], state["answer"], config=config)
        if facts:
            with session_scope() as db:
                repo.add_memories(db, state["patient_id"], facts, state["conversation_id"])
    except Exception as exc:  # memory is best-effort; never fail the turn
        log.warning("Memory extraction failed: %s", exc)
    return {}


def _after_screen(state: ChatState) -> str:
    return "emergency" if state.get("emergency") else "load_context"


def _after_triage(state: ChatState) -> str:
    route = state.get("route")
    if route == "emergency":
        return "emergency"
    if state["mode"] == "general" and route == "ra" and not state.get("handoff_already_offered"):
        return "handoff"
    if state["mode"] == "general" and route == "ra_possible":
        return "generate"  # screening questions only: no knowledge-base or web search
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
    g.add_conditional_edges("screen", _after_screen, {"emergency": "emergency", "load_context": "load_context"})
    g.add_edge("emergency", "persist")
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


def open_ra_conversation(patient_id: int, summary: str, ui_lang: str = "en") -> int:
    """Start an RA conversation that opens with what the patient already said in the General chat."""
    lang = "ar" if (detect_language(summary) if summary else ui_lang).startswith("ar") else "en"
    title = {"en": "From the General chat", "ar": "من المحادثة العامة"}[lang]
    intro = HANDOFF_INTRO[lang].format(summary=summary or HANDOFF_NO_SUMMARY[lang])
    with session_scope() as db:
        conv = repo.create_conversation(db, patient_id, ChatType.ra, title=title)
        repo.add_message(db, conv.id, "assistant", intro, language=lang, flags={"handoff_intro": True})
        return conv.id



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
             images: list[dict] | None = None) -> ChatState:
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
                 "question": question, "images": images or []},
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
