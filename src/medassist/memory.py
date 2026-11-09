"""Long-term patient memory: distil durable facts from each exchange."""
from __future__ import annotations

import json
import re

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

EXTRACT_PROMPT = """\
Extract durable, clinically relevant facts about the PATIENT from this exchange, to remember in future
consultations. Only include facts the patient stated or confirmed (symptoms with duration, diagnoses,
medications, allergies, lab values, procedures, family history, lifestyle). Do not include advice given by
the assistant, guesses, or transient small talk. Write each fact in English, short and specific.

Return ONLY a JSON array: [{"fact": "...", "category": "symptom|diagnosis|medication|allergy|lab|history|lifestyle|family"}]
Return [] if nothing qualifies.
"""


def parse_json_array(text: str) -> list[dict]:
    match = re.search(r"\[.*\]", text, re.DOTALL)
    if not match:
        return []
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    return [d for d in data if isinstance(d, dict) and d.get("fact")]


def extract_facts(llm: BaseChatModel, user_text: str, assistant_text: str, config: dict | None = None) -> list[dict]:
    msgs = [
        SystemMessage(EXTRACT_PROMPT),
        HumanMessage(f"PATIENT: {user_text}\n\nASSISTANT: {assistant_text}"),
    ]
    out = llm.invoke(msgs, config=config)
    return parse_json_array(str(out.content))


def format_memories(facts: list[str]) -> str:
    return "\n".join(f"- {f}" for f in facts) if facts else "(none recorded yet)"
