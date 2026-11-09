"""LangGraph consultation graph, shared by the General and RA specialist chats.

    START → screen ─┬─(emergency)→ emergency ───────────────────────────────┐
                    └─→ load_context → rewrite_query → retrieve → generate ─┴→ persist → END

Session memory   = recent messages of this conversation (Postgres).
Long-term memory = PatientMemory facts distilled by `persist` after each turn.
"""
from __future__ import annotations

import json
import logging
import re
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
from medassist.graphs.prompts import GENERAL_MODE_PROMPT, RA_MODE_PROMPT, REWRITE_PROMPT, SPECIALIST_HINT
from medassist.i18n import detect_language, response_language_instruction
from medassist.llm import get_chat_model
from medassist.observability import run_config
from medassist import colloquial
from medassist.rag.retriever import Source, format_context, retrieve
from medassist.safety import SAFETY_SYSTEM_PROMPT, emergency_message, ra_signal_score, screen_emergency
from medassist.tools.glossary import load_glossary
from medassist.tools.web_search import web_search

log = logging.getLogger(__name__)

Mode = Literal["general", "ra"]


class ChatState(TypedDict, total=False):
    mode: Mode
    patient_id: int
    conversation_id: int
    question: str
    language: str
    history: list[dict]
    profile: dict
    memories: list[str]
    patient_docs: list[str]
    emergency: bool
    emergency_categories: list[str]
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
    return {
        "answer": emergency_message(state["language"], state["emergency_categories"]),
        "sources": [],
        "flags": {"emergency": True, "categories": state["emergency_categories"]},
    }


def load_context(state: ChatState) -> ChatState:
    s = get_settings()
    with session_scope() as db:
        patient = repo.get_patient(db, state["patient_id"])
        profile = repo.patient_profile_dict(patient) if patient else {}
        profile["history"] = [f"{h.category}: {h.description}" for h in repo.list_history(db, state["patient_id"])[:20]]
        memories = [m.fact for m in repo.recent_memories(db, state["patient_id"], s.long_term_memory_items)]
        history = [
            {"role": m.role, "content": m.content}
            for m in repo.recent_messages(db, state["conversation_id"], s.session_history_turns * 2)
        ]
        docs = []
        for d in repo.list_documents(db, state["patient_id"])[:5]:
            if d.extracted_data or d.extracted_text:
                summary = json.dumps(d.extracted_data, ensure_ascii=False) if d.extracted_data else d.extracted_text[:800]
                docs.append(f"{d.kind.value} '{d.filename}' ({d.uploaded_at:%Y-%m-%d}): {summary}")
    return {"profile": profile, "memories": memories, "history": history, "patient_docs": docs}


def _history_messages(history: list[dict]) -> list[BaseMessage]:
    return [HumanMessage(h["content"]) if h["role"] == "user" else AIMessage(h["content"]) for h in history]


def rewrite_query(state: ChatState, config: RunnableConfig) -> ChatState:
    question = state["question"]
    if not state.get("history") and state["language"] == "en":
        return {"search_query": question, "term_hints": ""}
    hints = colloquial.hint_block(question)
    system = REWRITE_PROMPT + (
        f"\nTERM HINTS (everyday / Egyptian Arabic → medical English; use them):\n{hints}\n" if hints else "")
    msgs = [SystemMessage(system), *_history_messages(state["history"][-6:]), HumanMessage(question)]
    try:
        q = str(get_chat_model(temperature=0).invoke(msgs, config=config).content).strip()
    except Exception as exc:
        log.warning("Query rewrite failed: %s", exc)
        q = ""
    if not q:  # no model answer: search with the question plus the English terms we recognised
        q = " ".join([question, *colloquial.english_terms(question)])
    return {"search_query": q, "term_hints": hints}


def retrieve_node(state: ChatState) -> ChatState:
    k = get_settings().retrieval_k
    query = state["search_query"]
    sources: list[Source] = retrieve(state["mode"], query, k=k)
    # General chat always consults the live web; RA chat only when its KB is thin.
    if state["mode"] == "general" or len(sources) < 2:
        sources += web_search(query)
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


def generate(state: ChatState, config: RunnableConfig) -> ChatState:
    mode_prompt = GENERAL_MODE_PROMPT if state["mode"] == "general" else RA_MODE_PROMPT
    flags = dict(state.get("flags") or {})

    convo_text = " ".join([h["content"] for h in state.get("history", []) if h["role"] == "user"] + [state["question"]])
    extra = ""
    if state["mode"] == "general" and ra_signal_score(convo_text) >= 2:
        extra = SPECIALIST_HINT
        flags["suggest_specialist"] = "ra"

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
            "PATIENT DOCUMENTS (extracted):\n" + ("\n".join(state.get("patient_docs", [])) or "(none)"),
            *([f"WORDS THE PATIENT USED (everyday meaning — interpret them this way):\n{state['term_hints']}"]
              if state.get("term_hints") else []),
            "CONTEXT:\n" + format_context(sources),
            "GLOSSARY (use these plain-language definitions when you mention the term):\n"
            + _glossary_block(state["question"] + " " + " ".join(s.snippet for s in sources), state["language"]),
        ]
    )
    msgs = [SystemMessage(system), *_history_messages(state.get("history", [])), HumanMessage(state["question"])]
    answer = str(get_chat_model().invoke(msgs, config=config).content)
    return {"answer": answer, "flags": flags}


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


# ---------------- graph ----------------
@lru_cache
def build_graph():
    g = StateGraph(ChatState)
    g.add_node("screen", screen)
    g.add_node("emergency", emergency)
    g.add_node("load_context", load_context)
    g.add_node("rewrite_query", rewrite_query)
    g.add_node("retrieve", retrieve_node)
    g.add_node("generate", generate)
    g.add_node("persist", persist)

    g.add_edge(START, "screen")
    g.add_conditional_edges("screen", _after_screen, {"emergency": "emergency", "load_context": "load_context"})
    g.add_edge("emergency", "persist")
    g.add_edge("load_context", "rewrite_query")
    g.add_edge("rewrite_query", "retrieve")
    g.add_edge("retrieve", "generate")
    g.add_edge("generate", "persist")
    g.add_edge("persist", END)
    return g.compile()


def run_chat(mode: Mode, patient_id: int, patient_code: str, conversation_id: int, question: str) -> ChatState:
    import time

    from medassist.observability import span, track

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
                {"mode": mode, "patient_id": patient_id, "conversation_id": conversation_id, "question": question},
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
        specialist_suggested=flags.get("suggest_specialist", ""),
        sources_kb=sum(1 for s in sources if s.get("origin") == "kb"),
        sources_web=sum(1 for s in sources if s.get("origin") == "web"),
        sources_corroborating=sum(len(s.get("also_cited") or []) for s in sources),
        latency_ms=int((time.perf_counter() - started) * 1000),
    )
    return out
