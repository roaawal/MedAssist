"""Medicine brand names used in Egypt → the generic name (data/egypt_brands.json).

Patients know their medicines by the brand on the box ("كتافلام", "Brufen"). Recognising them lets the search
use the generic name (the knowledge base and drug labels are written that way) and lets the answer name both.
The list is not checked against the Egyptian Drug Authority register until a pharmacist marks each entry
"verified", so every hint tells the answer writer to present the generic name as the usual one and to suggest
confirming with the pharmacist.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

from medassist.colloquial import _has_phrase, _tokens  # the same tolerant Arabic matching as the term map
from medassist.config import PROJECT_ROOT

BRANDS_FILE = PROJECT_ROOT / "data" / "egypt_brands.json"


@lru_cache
def _entries(path: Path = BRANDS_FILE) -> tuple[tuple[re.Pattern, tuple[tuple[str, ...], ...], dict], ...]:
    if not path.exists():
        return ()
    out = []
    for e in json.loads(path.read_text(encoding="utf-8"))["brands"]:
        # Latin name: whole word, any case, hyphen or space inside ("Depo-Medrol" = "depo medrol")
        parts = re.split(r"[-\s]+", e["brand"].lower())
        latin = re.compile(r"(?<![a-z0-9])" + r"[-\s]?".join(map(re.escape, parts)) + r"(?![a-z0-9])")
        arabic = tuple(tuple(_tokens(p)) for p in e.get("ar", []))
        out.append((latin, arabic, e))
    return tuple(out)


def find_brands(text: str) -> list[dict]:
    """Brand entries named in `text`, in list order, each once."""
    if not text:
        return []
    low, tokens = text.lower(), _tokens(text)
    found = [e for latin, arabic, e in _entries()
             if latin.search(low) or any(p and _has_phrase(tokens, p) for p in arabic)]
    # The longest name wins: "Depo-Medrol" is not also "Medrol", "Panadol Extra" is not also "Panadol".
    names = [re.sub(r"[-\s]+", " ", e["brand"].lower()) for e in found]
    return [e for e, n in zip(found, names) if not any(n != other and n in other for other in names)]


def describe(e: dict) -> str:
    return f"{e['brand']} → {e['generic']} ({e['class']})"


def hint_block(text: str, limit: int = 8) -> str:
    """Prompt lines for the brands in `text`; '' when none."""
    found = find_brands(text)[:limit]
    if not found:
        return ""
    lines = [f"- {describe(e)}{'' if e.get('verified') else ' [brand list not yet checked by a pharmacist]'}"
             for e in found]
    return ("Medicine brand names (Egypt) → generic name. Search with the generic name. In the answer, name both "
            "(brand and generic), say the generic is what this brand usually contains, and suggest the patient "
            "confirms with their pharmacist, because strengths and combinations differ between packs:\n"
            + "\n".join(lines))


def generic_names(text: str) -> list[str]:
    return [e["generic"] for e in find_brands(text)]


def annotate(medicines: list[str]) -> list[str]:
    """Profile medicines with the usual generic name added where the brand is recognised."""
    out = []
    for m in medicines:
        found = find_brands(m)
        out.append(f"{m} (usually {', '.join(e['generic'] for e in found)})" if found else m)
    return out
