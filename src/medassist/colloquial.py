"""Egyptian / everyday Arabic health words → the English medical term (data/colloquial_terms.json).

Used to guide the Arabic → English search-query rewrite and the answer, so "خشونة" is searched as
osteoarthritis (not rheumatoid arthritis) and "ورم" as swelling (not a tumour). The JSON file is meant to be
extended by clinicians; no code change needed.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

from medassist.config import PROJECT_ROOT

TERMS_FILE = PROJECT_ROOT / "data" / "colloquial_terms.json"

_DIACRITICS = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭـ]")  # harakat + tatweel
_LETTERS = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه", "ؤ": "و", "ئ": "ي"})
_TOKEN = re.compile(r"[؀-ۿ]+|[a-z0-9]+")
# Attached particles: و ف ب ك ل + the article. Longest first.
_PREFIXES = ("وبال", "وال", "بال", "فال", "كال", "لل", "ال", "و", "ف", "ب", "ك", "ل")


def normalize(text: str) -> str:
    return _DIACRITICS.sub("", text).translate(_LETTERS).lower()


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall(normalize(text))


def _stem_variants(token: str) -> set[str]:
    out = {token}
    for p in _PREFIXES:
        if token.startswith(p) and len(token) - len(p) >= 3:
            out.add(token[len(p):])
    return out


def _token_matches(text_tok: str, term_tok: str) -> bool:
    for v in _stem_variants(text_tok):
        if v == term_tok:
            return True
        # suffixes: ركبتي / ركبته (ة→ت before a pronoun), تورمات, …
        base = term_tok[:-1] + "ت" if term_tok.endswith("ه") else term_tok
        if len(term_tok) >= 4 and (v.startswith(term_tok) or v.startswith(base)):
            return True
    return False


@lru_cache
def _entries(path: Path = TERMS_FILE) -> tuple[tuple[tuple[tuple[str, ...], ...], dict], ...]:
    if not path.exists():
        return ()
    out = []
    for e in json.loads(path.read_text(encoding="utf-8")):
        phrases = tuple(tuple(t[2:] if t.startswith("ال") and len(t) > 4 else t for t in _tokens(p)) for p in e["ar"])
        out.append((phrases, e))
    return tuple(out)


def _has_phrase(tokens: list[str], phrase: tuple[str, ...]) -> bool:
    n = len(phrase)
    return any(all(_token_matches(tokens[i + j], phrase[j]) for j in range(n)) for i in range(len(tokens) - n + 1))


def find_terms(text: str) -> list[dict]:
    """Entries whose Arabic wording appears in `text` (tolerant of diacritics, hamza forms and ال/و/ب prefixes)."""
    tokens = _tokens(text)
    if not tokens:
        return []
    return [e for phrases, e in _entries() if any(_has_phrase(tokens, p) for p in phrases)]


def hint_block(text: str, limit: int = 8) -> str:
    """Lines for a prompt; '' when nothing matched."""
    lines = []
    for e in find_terms(text)[:limit]:
        note = f" — {e['note']}" if e.get("note") else ""
        lines.append(f"- {e['ar'][0]} → {e['en']}{note}")
    return "\n".join(lines)


def english_terms(text: str) -> list[str]:
    return [e["en"] for e in find_terms(text)]
