"""Bilingual medical glossary: curated entries first, LLM explanation as fallback."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage

from medassist.config import PROJECT_ROOT
from medassist.i18n import response_language_instruction

GLOSSARY_FILE = PROJECT_ROOT / "data" / "glossary.json"


@lru_cache
def load_glossary(path: Path = GLOSSARY_FILE) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def lookup(term: str) -> list[dict]:
    q = term.strip().lower()
    if not q:
        return []
    hits = []
    for entry in load_glossary():
        names = [entry["term_en"].lower(), entry.get("term_ar", "")] + [a.lower() for a in entry.get("aliases", [])]
        if any(q == n or q in n for n in names if n):
            hits.append(entry)
    return hits


def explain_with_llm(term: str, lang: str) -> str:
    from medassist.llm import get_chat_model

    msgs = [
        SystemMessage(
            "Explain the medical term for a patient in 2–4 plain sentences: what it means, and why a doctor might "
            "mention it. No diagnosis or treatment advice. " + response_language_instruction(lang)
        ),
        HumanMessage(term),
    ]
    return str(get_chat_model().invoke(msgs).content)
