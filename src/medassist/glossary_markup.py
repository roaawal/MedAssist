"""Medical terms in chat answers: shown in bold, with the plain-language meaning on hover (or tap).

Meanings come from two places:
- the curated glossary (data/glossary.json), matched by English or Arabic name or an alias; these always win;
- the model that writes the answer: it adds a block after the answer listing the terms it used with a short meaning
  (TERMS_PROMPT). `split_terms` cuts that block off before the answer is shown, checked or saved, so everything else
  in the app sees the same clean answer; the meanings are kept in the message flags ("terms").

`annotate(markdown, lang, terms)` wraps the first mention of each term in a small HTML span; the page CSS (ui.py,
`.gl`) draws the tooltip.

Safety: the answer comes from a language model, so any HTML in it is neutralised first ("<" becomes "&lt;", which
Markdown still shows as "<"); the only HTML on the page is the span made here, with the meaning escaped.
Links, inline code and bare URLs are left untouched.
"""
from __future__ import annotations

import html
import json
import re
from functools import lru_cache

from medassist.tools.glossary import load_glossary

_AR = "؀-ۿ"
# Arabic attaches "and", "with", "for", "the" to the front of a word: "والميثوتريكسات", "بالكورتيزون".
_AR_PREFIX = r"(?:و|ف|ب|ل|ك)?(?:ال|لل)?"
# Spans the markers must not touch: [link text](url), `code`, and bare web addresses.
_PROTECTED = re.compile(r"\[[^\]\n]*\]\([^)\n]*\)|`[^`\n]*`|https?://\S+")


TERMS_MARKER = "<<<TERMS>>>"
TERMS_PROMPT = (
    "TERM MEANINGS (shown to the patient on hover, not as text): after your answer, on a new line, write "
    + TERMS_MARKER + " followed by a JSON array of the medical terms, medicine names and test names you used in the "
    'answer, at most 8: [{"term": "<exactly as written in your answer>", "meaning": "<one or two plain sentences for '
    'a patient>"}]. Write each meaning in the language of your answer. Skip everyday words. Write [] if there are '
    "none. Nothing after the JSON. Never mention this list in the answer itself."
)
_MAX_TERMS = 8


def split_terms(raw: str) -> tuple[str, list[dict]]:
    """(the answer without the term block, the terms with meanings). A missing or broken block gives no terms;
    terms that do not appear in the answer are dropped."""
    answer, _, block = (raw or "").partition(TERMS_MARKER)
    answer = answer.rstrip()
    match = re.search(r"\[.*\]", block, re.DOTALL)
    try:
        items = json.loads(match.group(0)) if match else []
    except json.JSONDecodeError:
        items = []
    terms, seen = [], set()
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict):
            continue
        term, meaning = str(item.get("term") or "").strip(), str(item.get("meaning") or "").strip()
        if (2 <= len(term) <= 60 and 10 <= len(meaning) <= 400 and term.lower() not in seen
                and term.lower() in answer.lower()):
            seen.add(term.lower())
            terms.append({"term": term, "meaning": meaning})
        if len(terms) == _MAX_TERMS:
            break
    return answer, terms


def _name_pattern(name: str) -> str:
    escaped = re.escape(name).replace(r"\ ", r"[\s\-]+")  # "anti CCP" also matches "anti-CCP"
    if re.search(f"[{_AR}]", name):
        core = escaped[len(re.escape("ال")):] if name.startswith("ال") else escaped
        return rf"(?<![{_AR}]){_AR_PREFIX}{core}(?![{_AR}])"
    if name.isupper() and len(name) <= 5:  # short abbreviations (RA, CRP, ESR) only in capitals
        return rf"(?<![\w-])(?-i:{escaped})(?![\w-])"
    return rf"(?<![\w-]){escaped}(?![\w-])"


def _glossary_names() -> list[tuple[str, int]]:
    names: list[tuple[str, int]] = []
    for i, entry in enumerate(load_glossary()):
        for name in [entry.get("term_en", ""), entry.get("term_ar", ""), *entry.get("aliases", [])]:
            name = name.strip()
            if len(name) >= 2:
                names.append((name, i))
    return names


@lru_cache
def _glossary_regex() -> re.Pattern | None:
    names = _glossary_names()
    return re.compile("|".join(_name_pattern(n) for n, _ in names), re.IGNORECASE) if names else None


@lru_cache(maxsize=512)
def _matcher(extra: tuple[tuple[str, str], ...] = ()) -> tuple[re.Pattern | None, list[tuple[str, int]], list[dict]]:
    """One regex for every name, longest first; the entry each named group belongs to; the entries.
    `extra` = (term, meaning) pairs from the model. A model term that contains a glossary name is left out, so the
    glossary's checked meaning is the one shown."""
    entries = list(load_glossary())
    names = _glossary_names()
    known = _glossary_regex()
    for term, meaning in extra:
        if known is not None and known.search(term):
            continue
        entries.append({"term_en": term, "definition_en": meaning})
        names.append((term, len(entries) - 1))
    if not names:
        return None, [], entries
    names.sort(key=lambda item: len(item[0]), reverse=True)
    pattern = "|".join(f"(?P<g{n}>{_name_pattern(name)})" for n, (name, _) in enumerate(names))
    return re.compile(pattern, re.IGNORECASE), names, entries


def _span(text: str, entry: dict, lang: str) -> str:
    meaning = entry.get("definition_ar") if lang == "ar" and entry.get("definition_ar") else entry["definition_en"]
    title = entry.get("term_ar") if lang == "ar" and entry.get("term_ar") else entry["term_en"]
    tip = html.escape(f"{title}: {meaning}", quote=True)
    return f'<span class="gl" tabindex="0" data-tip="{tip}"><b>{text}</b></span>'


def annotate(markdown: str, lang: str = "en", terms: list[dict] | None = None) -> str:
    """The answer with medical terms marked (first mention of each only). `lang` picks the glossary meaning's
    language; `terms` are the model's {"term", "meaning"} pairs for this answer (already in its language)."""
    text = (markdown or "").replace("<", "&lt;")
    extra = tuple((str(t.get("term", "")).strip(), str(t.get("meaning", "")).strip()) for t in (terms or [])
                  if isinstance(t, dict) and len(str(t.get("term", "")).strip()) >= 2 and t.get("meaning"))
    regex, names, glossary = _matcher(extra)
    if regex is None or not text:
        return text
    seen: set[int] = set()

    def mark(m: re.Match) -> str:
        entry_index = names[int(m.lastgroup[1:])][1]
        if entry_index in seen:
            return m.group(0)
        seen.add(entry_index)
        return _span(m.group(0), glossary[entry_index], lang)

    out, last = [], 0
    for protected in _PROTECTED.finditer(text):
        out.append(regex.sub(mark, text[last:protected.start()]))
        out.append(protected.group(0))
        last = protected.end()
    out.append(regex.sub(mark, text[last:]))
    return "".join(out)
