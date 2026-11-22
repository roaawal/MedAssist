"""Long-term patient memory: distil durable facts from each exchange, and retire facts that are no longer true."""
from __future__ import annotations

import json
import re
from datetime import datetime

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

# Facts that matter in every answer, however old: they are always given to the model (the rest: newest first).
KEY_CATEGORIES = ("allergy", "medication", "diagnosis")

EXTRACT_PROMPT = """\
Extract durable, clinically relevant facts about the PATIENT from this exchange, to remember in future
consultations. Only include facts the patient stated or confirmed (symptoms with duration, diagnoses,
medications, allergies, lab values, procedures, family history, lifestyle). Do not include advice given by
the assistant, guesses, or transient small talk. Write each fact in English, short and specific.

KNOWN FACTS lists what is already remembered, numbered. Do not repeat a known fact. When the patient says a known
fact is no longer true or has changed (stopped or changed a medicine or dose, a symptom has gone, a corrected
value or diagnosis), put its number in "outdated" AND always add a new fact saying what changed, so the record
keeps the change (e.g. "Stopped methotrexate because of nausea", "Morning stiffness has gone"). Never mark a fact
outdated unless the patient said so.

Return ONLY a JSON object:
{"facts": [{"fact": "...", "category": "symptom|diagnosis|medication|allergy|lab|history|lifestyle|family"}],
 "outdated": [<numbers from KNOWN FACTS>]}
Return {"facts": [], "outdated": []} if nothing qualifies.
"""


def parse_json_array(text: str) -> list[dict]:
    match = re.search(r"\[.*\]", text, re.DOTALL)
    if not match:
        return []
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    return [d for d in data if isinstance(d, dict) and d.get("fact")] if isinstance(data, list) else []


def parse_extraction(text: str) -> tuple[list[dict], list[int]]:
    """(new facts, numbers of known facts that are no longer true). A bare array is read as facts only."""
    data = None
    match = re.search(r"\{.*\}", text or "", re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            data = None
    if not isinstance(data, dict) or not ({"facts", "outdated"} & set(data)):
        return parse_json_array(text), []
    facts = [d for d in data.get("facts") or [] if isinstance(d, dict) and d.get("fact")]
    outdated = [n for n in data.get("outdated") or [] if isinstance(n, int) and not isinstance(n, bool)]
    return facts, outdated


def extract_facts(llm: BaseChatModel, user_text: str, assistant_text: str, config: dict | None = None,
                  known: list[str] | None = None) -> tuple[list[dict], list[int]]:
    """(new facts, 0-based indexes into `known` of facts the patient said are no longer true)."""
    known = known or []
    known_block = "\n".join(f"{i}. {fact}" for i, fact in enumerate(known, 1)) or "(none)"
    msgs = [
        SystemMessage(EXTRACT_PROMPT),
        HumanMessage(f"KNOWN FACTS:\n{known_block}\n\nPATIENT: {user_text}\n\nASSISTANT: {assistant_text}"),
    ]
    out = llm.invoke(msgs, config=config)
    facts, numbers = parse_extraction(str(out.content))
    return facts, sorted({n - 1 for n in numbers if 1 <= n <= len(known)})


def describe(fact: str, category: str, noted: datetime | None) -> str:
    """One memory line for the model: the fact, its kind and the day it was noted."""
    return f"{fact} ({category}" + (f", noted {noted:%Y-%m-%d})" if noted else ")")


def format_memories(facts: list[str]) -> str:
    return "\n".join(f"- {f}" for f in facts) if facts else "(none recorded yet)"
