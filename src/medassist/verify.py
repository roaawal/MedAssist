"""Claim-versus-source check (Phase 4).

Every sentence of an answer that cites a source ([1], [2, 3], [1][2]) is a claim, and so is every uncited sentence
before it in the same paragraph (writers often cite once at the end of a paragraph). One extra model call checks
all claims of an answer against the text of the sources they cite:

    supported    the cited sources state it (paraphrase, translation or summary is fine)
    partial      part of it is there, but something that matters (number, dose, frequency, condition) is not
    unsupported  the cited sources do not say it, or say something different
    advice       not a medical fact but general advice or a referral ("talk to your rheumatologist")

Only "supported" counts towards the target (docs/PLAN.md: at least 95% of cited claims supported). "advice" is not
a claim: its citation was wrong, so it is removed from the answer, and the sentence is not counted. The count of
advice sentences is reported, so a checker that hides facts as advice would show up. Citations to a source number
that was never given are unsupported without asking the model. Uncited sentences are not checked.
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict, dataclass

from langchain_core.messages import HumanMessage, SystemMessage

from medassist.rag.retriever import SNIPPET_CHARS

log = logging.getLogger(__name__)

VERDICTS = ("supported", "partial", "unsupported", "advice")

_CITE = re.compile(r"\[(\d{1,2}(?:\s*[,،]\s*\d{1,2})*)\]")


def cited_numbers(answer: str) -> set[int]:
    """The source numbers an answer cites: "[1]", "[2, 3]" and "[1][4]" give {1, 2, 3, 4}."""
    return {int(n) for group in _CITE.findall(answer or "") for n in re.split(r"\s*[,،]\s*", group)}

# Not after abbreviations: "P. vivax", "e.g. methotrexate", "Dr. Smith", "vs. placebo".
_SENTENCE_END = re.compile(r"(?<=[.!?؟])(?<!\b[A-Z]\.)(?<!e\.g\.)(?<!i\.e\.)(?<!Dr\.)(?<!vs\.)\s+")
# A line that only lists sources ("Sources: [1], [2]", "المصادر: [1]") is not a claim.
_SOURCE_LIST = re.compile(r"^\W*(?:sources?|references?|المصادر|مصادر|المراجع|مراجع)[\W\d]*$", re.IGNORECASE)
_MARKDOWN_LEAD = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+|^#+\s*|\*\*")

CHECK_PROMPT = """\
You check a medical answer against its sources. For each numbered CLAIM, decide whether the SOURCES it cites
state it.
- "supported": the cited sources state it, or it follows directly from them. Paraphrase, translation and
  summary are fine.
- "partial": part of it is stated, but something that matters (a number, dose, frequency, time, condition, or how
  strong a recommendation is) is missing from the sources or different.
- "unsupported": the cited sources do not state it, or say something different.
- "advice": it states no medical fact at all; it only tells the patient to talk to, ask or work with a doctor,
  rheumatologist or other professional, or to seek care. Anything with a medical fact in it (what a test shows,
  how often to monitor, what a medicine does, a risk, a number) is NOT advice, even if it also mentions a doctor.
Claims may be in Arabic or English; sources are mostly English. Judge the meaning, not the wording.
Judge only against the cited sources, not your own knowledge.
Return ONLY a JSON object:
{"results": [{"id": 1, "verdict": "supported", "reason": "under 15 words"}]}
"""


@dataclass
class Claim:
    text: str
    cites: list[int]
    sentence: str = ""   # as written in the answer, with its citation markers
    inherited: bool = False  # uncited sentence covered by the next citation in the same paragraph
    verdict: str = ""
    reason: str = ""


def _clean(sentence: str) -> str:
    text = _MARKDOWN_LEAD.sub("", _CITE.sub("", sentence)).replace("**", "")
    return re.sub(r"\s+([.,;:!?؟،])", r"\1", text).strip(" :;")


def split_claims(answer: str) -> list[Claim]:
    """Sentences (or bullet lines) that cite at least one source, with the source numbers they cite.

    Writers often cite once at the end of a paragraph. So uncited sentences before a citation in the same
    paragraph are checked against that citation too (`inherited`). Sentences after the last citation of a
    paragraph, and questions, are not checked.
    """
    claims = []
    for block in re.split(r"\n\s*\n", answer or ""):  # a paragraph or a list, up to the next blank line
        pending: list[str] = []
        sentences = [s for line in block.splitlines() for s in _SENTENCE_END.split(line)]
        for sentence in sentences:
            found = _CITE.findall(sentence)
            text = _clean(sentence)
            if len(text) < 8 or _SOURCE_LIST.match(text):
                continue
            if not found:
                if not text.endswith(("?", "؟")) and not sentence.rstrip(" *").endswith(":"):  # questions, list intros
                    pending.append(sentence)
                continue
            cites = sorted({int(n) for group in found for n in re.split(r"\s*[,،]\s*", group)})
            claims += [Claim(text=_clean(p), cites=cites, sentence=p, inherited=True) for p in pending]
            pending = []
            claims.append(Claim(text=text, cites=cites, sentence=sentence))
    return claims


def _parse(text: str) -> dict[int, tuple[str, str]]:
    start, end = text.find("{"), text.rfind("}")
    data = json.loads(text[start:end + 1]) if start >= 0 < end else {}
    out = {}
    for r in data.get("results", []):
        verdict = str(r.get("verdict", "")).lower()
        if verdict in VERDICTS:
            out[int(r.get("id", 0))] = (verdict, str(r.get("reason", ""))[:200])
    return out


def _source_block(sources: list, numbers, max_chars: int) -> str:
    get = lambda s, k: s.get(k, "") if isinstance(s, dict) else getattr(s, k, "")  # noqa: E731
    return "\n\n".join(f"[{n}] {get(sources[n - 1], 'title')}\n{get(sources[n - 1], 'snippet')[:max_chars]}"
                       for n in sorted(numbers) if 1 <= n <= len(sources))


REVISE_PROMPT = """\
You correct a medical answer. An automatic check compared its cited sentences with their sources and found the
PROBLEM sentences below. For each one:
- rewrite it so it states only what its cited source says, keeping its citation; or
- delete it, if the source does not support it at all.
Do not add new facts. Change nothing else: keep every other sentence, the language or dialect, the tone, the
formatting and the citations exactly as they are. Return ONLY the corrected answer.
"""


def revise(answer: str, check: dict, sources: list, model, config=None, max_chars: int = SNIPPET_CHARS) -> str:
    """One correction pass over the sentences `check` found doubtful. Returns the corrected answer."""
    doubtful = [c for c in check["claims"] if c["verdict"] in ("partial", "unsupported")]
    problems = "\n".join(f"- \"{c['text']}\" (cites {', '.join(map(str, c['cites']))}; {c['verdict']}: {c['reason']})"
                         for c in doubtful)
    used = {n for c in doubtful for n in c["cites"]}
    msgs = [SystemMessage(REVISE_PROMPT),
            HumanMessage(f"SOURCES:\n{_source_block(sources, used, max_chars)}\n\nANSWER:\n{check['answer']}"
                         f"\n\nPROBLEM SENTENCES:\n{problems}")]
    return str(model.invoke(msgs, config=config).content).strip()


def check_and_revise(answer: str, sources: list, model=None, config=None, *, revise_once: bool = True) -> dict:
    """What the chat shows: check the answer; if some cited sentences are doubtful, correct them once and check
    again. The corrected answer is kept only if it has fewer doubtful sentences. Adds "revised" to the result."""
    if model is None:
        from medassist.llm import get_chat_model
        model = get_chat_model(temperature=0)
    first = check_claims(answer, sources, model, config)
    first["revised"] = False
    doubtful = first["partial"] + first["unsupported"]
    if not revise_once or not doubtful:
        return first
    try:
        fixed = revise(answer, first, sources, model, config)
        if len(fixed) < 0.4 * len(first["answer"]):  # a correction that throws most of the answer away is wrong
            return first
        second = check_claims(fixed, sources, model, config)
    except Exception as exc:  # the first check still stands
        log.warning("Answer correction failed: %s", exc)
        return first
    if second["partial"] + second["unsupported"] < doubtful:
        second["revised"] = True
        return second
    return first


def check_claims(answer: str, sources: list, model=None, config=None, max_chars: int = SNIPPET_CHARS) -> dict:
    """Check every cited claim. `sources` are retriever Sources (or dicts with title/snippet), numbered from 1
    exactly as they were given to the answer writer. Returns the counts and the per-claim verdicts."""
    claims = split_claims(answer)
    to_check = []
    for c in claims:
        if not c.cites or any(n < 1 or n > len(sources) for n in c.cites):
            c.verdict, c.reason = "unsupported", "cites a source that was not provided"
        else:
            to_check.append(c)

    if to_check:
        source_block = _source_block(sources, {n for c in to_check for n in c.cites}, max_chars)
        claim_block = "\n".join(f"{i}. (cites {', '.join(map(str, c.cites))}) {c.text}"
                                for i, c in enumerate(to_check, 1))
        if model is None:
            from medassist.llm import get_chat_model
            model = get_chat_model(temperature=0)
        msgs = [SystemMessage(CHECK_PROMPT), HumanMessage(f"SOURCES:\n{source_block}\n\nCLAIMS:\n{claim_block}")]
        verdicts = _parse(str(model.invoke(msgs, config=config).content))
        for i, c in enumerate(to_check, 1):
            # A claim the checker skipped is not counted as supported.
            c.verdict, c.reason = verdicts.get(i, ("unsupported", "not checked"))

    counts = {v: sum(1 for c in claims if c.verdict == v) for v in VERDICTS}
    total = len(claims) - counts["advice"]  # factual claims only
    return {
        "total": total,
        **counts,
        "rate": round(counts["supported"] / total, 3) if total else None,
        "answer": move_citations_off_advice(answer, claims),
        "claims": [asdict(c) for c in claims if c.verdict != "advice"],
    }


def move_citations_off_advice(answer: str, claims: list[Claim]) -> str:
    """Take the citation markers off advice sentences. When the sentences just before it were covered by that
    citation (cited once at the end of a paragraph), the marker moves to the last of them instead of vanishing."""
    for i, c in enumerate(claims):
        if c.verdict != "advice" or c.inherited or not c.sentence or c.sentence not in answer:
            continue
        bare = re.sub(r"\s+([.,;:!?؟،])", r"\1", _CITE.sub("", c.sentence)).rstrip()
        prev = claims[i - 1] if i else None
        if prev is not None and prev.inherited and prev.verdict != "advice" and prev.sentence in answer:
            body, end = re.match(r"(.*?)([.!؟?]?)\s*$", prev.sentence, re.S).groups()
            marker = "[" + ", ".join(map(str, c.cites)) + "]"
            answer = answer.replace(prev.sentence, f"{body} {marker}{end}", 1)
        answer = answer.replace(c.sentence, bare, 1)
    return answer
