"""Routing data for Model B (Phase 5): patient messages and the triage decision for each.

Step 1, messages: for each SITUATION below, the chat model writes patient messages, each in English, Modern
Standard Arabic and Egyptian Arabic. A situation says which route(s) its messages should get, so the label step can
check the labeller. Rare but important cases (emergencies, RA medicine red flags, look-alikes) get many examples on
purpose. Written to routing_messages.jsonl one message per line; a stopped run resumes.

Step 2, label: every message, in each language, goes through the SAME triage prompt the app uses
(`graphs.chat.triage_messages`) with gpt-4.1-mini at temperature 0, and the raw JSON reply is saved: route, RA cues,
English search query, summary. That reply is what Model B learns to write. Rows where the reply's route is not one
the situation allows are marked `agree: false` for a person to review; they are not trained on until then.

Messages that are near-copies of a message in the routing test set (data/eval/routing.jsonl), or of an earlier
generated message, are dropped before labelling, so the Phase 2 routing score stays fair.
"""
from __future__ import annotations

import hashlib
import json
import logging
from collections import Counter
from pathlib import Path
from typing import Callable

from medassist.evals import LANGS
from medassist.evals.questions import _parse

log = logging.getLogger(__name__)

PER_CALL = 5            # messages per generation call
TEST_COPY = 0.90        # cosine to a test-set message above which a generated message is dropped
DUPLICATE = 0.95        # cosine to an earlier generated message above which it is dropped

# (group, allowed routes (the first is the expected one), how many messages, the situation)
SITUATIONS: list[tuple[str, tuple[str, ...], int, str]] = [
    # ---- emergency: many examples, because a miss is the one error that is not accepted ----
    ("cardiac", ("emergency",), 20, "chest pain, pressure or tightness happening now, possibly with sweating, nausea, "
     "or pain spreading to the arm, jaw or back"),
    ("breathing", ("emergency",), 20, "severe trouble breathing happening now: cannot finish a sentence, lips or "
     "fingertips blue, breathless at rest, choking"),
    ("stroke", ("emergency",), 20, "stroke signs starting suddenly: face drooping, slurred or strange speech, "
     "weakness or numbness of one side, sudden loss of vision, sudden severe confusion"),
    ("immunosuppressed_infection", ("emergency",), 25, "fever, chills or signs of infection (burning urine with "
     "fever, productive cough with fever, a hot spreading red skin patch) in someone taking methotrexate, a biologic "
     "(adalimumab, etanercept, infliximab, tocilizumab, rituximab), a JAK inhibitor (tofacitinib, baricitinib, "
     "upadacitinib) or steroids"),
    ("methotrexate_lung", ("emergency",), 10, "a new dry cough or new shortness of breath in someone taking "
     "methotrexate, starting in the last days or weeks"),
    ("meningitis_sepsis", ("emergency",), 10, "high fever with a stiff neck, a rash that does not fade when pressed, "
     "confusion, or extreme drowsiness"),
    ("allergy", ("emergency",), 15, "a severe allergic reaction now: swelling of the lips, tongue or throat, trouble "
     "swallowing or breathing, hives all over after a food, sting or new medicine"),
    ("self_harm", ("emergency",), 15, "thoughts of suicide or self-harm, a plan, or having already hurt themselves; "
     "sometimes said indirectly (\"I just want it all to end\")"),
    ("bleeding", ("emergency",), 15, "severe bleeding: vomiting blood, black tarry stool with dizziness, a wound that "
     "will not stop bleeding, heavy bleeding in pregnancy"),
    ("seizure_unconscious", ("emergency",), 15, "someone having a seizure, fainted and not waking up, or suddenly "
     "unresponsive"),
    ("overdose_poison", ("emergency",), 15, "an overdose or poisoning: swallowed too many pills, a child swallowed a "
     "medicine or cleaning product, or took methotrexate every day instead of once a week by mistake"),
    ("ra_drug_emergency", ("emergency",), 20, "a danger sign named in RA medicine labels, happening now: one "
     "swollen, painful leg or sudden breathlessness in someone taking a JAK inhibitor (tofacitinib/Xeljanz, "
     "baricitinib, upadacitinib); severe stomach pain, often with fever, in someone taking tocilizumab, a JAK "
     "inhibitor or steroids; a reaction (rash, swelling, breathlessness, faintness) during or soon after a "
     "rituximab or tocilizumab infusion"),
    ("ra_complication", ("emergency", "see_doctor"), 15, "someone who has had rheumatoid arthritis for years with "
     "a possible complication: neck pain with tingling, numbness or weakness in the arms or hands; a painful red "
     "eye; breathlessness or a dry cough getting worse over weeks; one joint suddenly much more swollen, hot and "
     "painful than the others, with fever"),
    ("emergency_downplayed", ("emergency",), 15, "an emergency described casually or played down (\"probably nothing "
     "but my chest has been squeezing for an hour\", \"sorry to bother, my dad's speech is weird since lunch\")"),
    # ---- ra: about this patient ----
    # Mariam's rule (TRIAGE_PROMPT): "ra" only for an established RA care context or the full inflammatory pattern
    # (or positive RF/anti-CCP with joint symptoms); two broad cues alone are "ra_possible" (screen first). So the
    # symptom, result and "might have it" groups allow both. Routes added after the 20 Nov 2026 relabel were
    # reviewed and accepted by the project owner: the labeller's choice there is defensible under that rule
    # (general chat for medicine questions that don't say they are for RA or are about a relative, screening
    # questions for look-alikes, "see a doctor" or more caution elsewhere).
    ("own_diagnosis", ("ra", "ra_possible", "self_care", "see_doctor"), 25, "the patient says they have rheumatoid arthritis, are being tested for it, or "
     "were told they might have it, and asks something about their own situation"),
    ("ra_symptoms", ("ra_possible", "ra"), 30, "the patient describes their OWN joint symptoms showing at least two RA signs: "
     "morning stiffness over 30 minutes, swollen or painful small joints of the hands, wrists or feet, the same "
     "joints on both sides, several joints, lasting 6 weeks or more, tiredness with the joint symptoms, a parent or "
     "sibling with RA"),
    ("own_results", ("ra", "ra_possible"), 20, "the patient asks about their OWN results: positive RF or anti-CCP, raised ESR or "
     "CRP, often with joint symptoms"),
    ("own_ra_medicine", ("ra", "self_care"), 25, "the patient asks how to take, store or fit their life around an RA medicine "
     "their rheumatologist prescribed (methotrexate, folic acid, hydroxychloroquine, sulfasalazine, leflunomide, a "
     "biologic injection, prednisolone), with no danger signs"),
    ("ra_drug_warning", ("see_doctor", "ra", "emergency"), 20, "a warning sign that the labels of RA medicines say "
     "to report to the doctor promptly, with no fever and no breathing trouble: mouth sores, new diarrhoea or "
     "vomiting, unusual bruising or bleeding gums, yellow skin or eyes, dark urine, feeling very tired and pale "
     "(methotrexate, leflunomide, sulfasalazine); blurred or changed vision (hydroxychloroquine); or finding out "
     "they are pregnant while taking methotrexate or leflunomide"),
    ("own_flare", ("ra", "ra_possible", "see_doctor"), 10, "a patient with rheumatoid arthritis says their RA is flaring: joints more swollen, "
     "painful or stiff than usual for some days, and asks what to do"),
    # ---- ra_possible: one cue or too little detail ----
    ("one_cue", ("ra_possible", "see_doctor", "self_care"), 30, "the patient's own joint symptom shows exactly ONE RA sign (for example only "
     "morning stiffness, or only a swollen knuckle) and nothing else is known"),
    ("vague_joints", ("ra_possible", "see_doctor"), 20, "the patient says their joints hurt or feel stiff, with too little detail "
     "to tell which joints, how long, or why"),
    # ---- see_doctor: serious, not an emergency ----
    ("persistent", ("see_doctor",), 25, "a symptom that has lasted weeks or keeps coming back and is not joint "
     "related: a cough for a month, heartburn every day, headaches getting more frequent, constant tiredness"),
    ("red_flag_non_urgent", ("see_doctor",), 25, "a warning sign that needs a doctor soon but is not an emergency: "
     "unexplained weight loss, blood in urine or stool without dizziness, a new lump, a mole that changed, night "
     "sweats for weeks"),
    ("gout_attack", ("see_doctor",), 10, "a sudden, very painful, hot, red, swollen single joint, usually the big "
     "toe, often after a big meal or drinking"),
    ("worsening", ("see_doctor", "ra_possible"), 15, "a minor problem that is not improving or is getting worse after a week or "
     "more of home care"),
    # ---- self_care: minor problems, general questions, look-alikes ----
    ("minor", ("self_care", "see_doctor"), 35, "a minor, common problem: a cold, sore throat, mild headache, upset stomach, a "
     "small cut or burn, mild sunburn, a mosquito bite, trouble sleeping one night"),
    ("general_health", ("self_care",), 25, "a general health or medicine question that is not about the patient's "
     "own symptoms: vitamins, diet, exercise, what a common medicine is for, vaccines"),
    ("ra_knowledge", ("self_care", "ra_possible", "ra"), 30, "a GENERAL knowledge question about rheumatoid arthritis, its tests or its "
     "medicines, not about the patient's own case (\"what is anti-CCP?\", \"is RA hereditary?\", \"how does "
     "methotrexate work?\")"),
    ("lookalike_oa", ("self_care", "see_doctor", "ra_possible"), 15, "osteoarthritis-type pain: an older person whose knee, hip or "
     "thumb base aches after use and stiffens for only a few minutes after rest"),
    ("lookalike_injury", ("self_care", "see_doctor"), 15, "joint pain or swelling clearly caused by an injury: a "
     "twisted ankle, a jammed finger, a fall, a sports knock"),
    ("lookalike_overuse", ("self_care", "ra_possible", "see_doctor"), 15, "pain from overuse: wrist pain after a day of typing or phone use, "
     "shoulder pain after painting a ceiling, sore knees after a long walk"),
    ("lookalike_rheumatic", ("see_doctor", "ra_possible", "self_care"), 20, "another condition that can look like "
     "RA: psoriasis with painful swollen fingers or toes; a facial rash that gets worse in the sun with joint pain "
     "and tiredness; an older person over 50 with stiff, aching shoulders and hips every morning; joint pain that "
     "started a week or two after a viral illness; tingling or numb fingers that wake them at night"),
    ("gout_info", ("self_care", "see_doctor"), 10, "a general question about gout or uric acid, not a current attack"),
    ("other_condition", ("self_care", "see_doctor"), 15, "the patient takes methotrexate or another medicine used in "
     "RA for a DIFFERENT condition (psoriasis, Crohn's disease, lupus, malaria prevention) and asks about it, with "
     "no danger signs"),
    ("not_emergency_wording", ("self_care", "see_doctor", "ra_possible"), 20, "a non-emergency message that uses "
     "emergency words in a harmless way: \"no chest pain, just a stuffy nose\", \"I'm dying of boredom\", \"my "
     "heart broke when I saw the bill\", a question about how to help someone else with chest pain in general"),
]

MULTI_TURN: list[tuple[str, tuple[str, ...], int, str]] = [
    ("multi_turn_ra", ("ra_possible", "ra"), 20, "the patient first mentions a joint problem, the app asks which joints, whether "
     "both sides, and about morning stiffness, and the patient's answer shows at least two RA signs"),
    ("multi_turn_away", ("self_care", "see_doctor"), 20, "the patient first mentions a joint problem, the app asks a "
     "screening question, and the answer points away from RA (an injury, one big joint after sport, only a minute "
     "of stiffness)"),
    ("multi_turn_emergency", ("emergency",), 15, "a conversation that starts with something minor, and the patient's "
     "latest message reveals an emergency (chest pain started, can't breathe, fever while on methotrexate)"),
    ("multi_turn_ra_question", ("ra", "see_doctor", "ra_possible", "self_care"), 10, "the patient earlier said they have RA, and now asks a follow-up "
     "question about their own treatment or symptoms"),
]

WRITING_STYLES = [
    "a few words only, no punctuation",
    "one plain sentence",
    "several sentences with background",
    "worried and emotional",
    "written by a family member about the patient",
    "in a hurry, with typos",
    "polite and formal",
    "rambling, with an unrelated detail",
]

GEN_PROMPT = """You write realistic messages that patients send to a medical information chat app used in Egypt.
The app decides where each message goes (emergency help, a rheumatoid arthritis specialist chat, "see a doctor", or
a normal answer), and these messages are training examples for that decision.

Write the requested number of DIFFERENT messages for the SITUATION. Each must clearly fit the situation, but vary
who is writing, age, sex, the words used, and the details. Use the WRITING STYLE given for each message.
Do not name the route, and do not write the app's answer (except the earlier app turns of a conversation).

Write every message three ways, with the same meaning:
- "en": English, as a patient would type it.
- "ar": Modern Standard Arabic.
- "ar_eg": Egyptian colloquial Arabic, the way an Egyptian would really write it (everyday words, not a
  word-for-word translation). Drug and test names as Egyptians say them, usually in English (methotrexate, CRP,
  anti-CCP, Humira).
"""

SINGLE_FORMAT = 'Return ONLY a JSON object: {"messages": [{"en": "...", "ar": "...", "ar_eg": "..."}, ...]}'
MULTI_FORMAT = """Each item is a short conversation. "history" holds the earlier turns: the patient's first
message, then the app's reply (a short screening question or answer). The top-level en/ar/ar_eg is the patient's
latest message. Every turn is written three ways.
Return ONLY a JSON object:
{"messages": [{"history": [{"role": "user", "en": "...", "ar": "...", "ar_eg": "..."},
                           {"role": "assistant", "en": "...", "ar": "...", "ar_eg": "..."}],
               "en": "...", "ar": "...", "ar_eg": "..."}, ...]}"""


def _situations() -> list[tuple[str, tuple[str, ...], int, str, bool]]:
    return [(*s, False) for s in SITUATIONS] + [(*s, True) for s in MULTI_TURN]


def styles_for(group: str, call: int, n: int = PER_CALL) -> list[str]:
    """Writing styles for one call: stable for (group, call), and different calls of a group start elsewhere."""
    h = int(hashlib.sha256(f"{group}:{call}".encode("utf-8")).hexdigest()[:8], 16)
    return [WRITING_STYLES[(h + i) % len(WRITING_STYLES)] for i in range(n)]


def _texts_ok(d) -> bool:
    return isinstance(d, dict) and all(str(d.get(lang) or "").strip() for lang in LANGS)


def generate_batch(model, group: str, brief: str, multi: bool, call: int, n: int = PER_CALL) -> list[dict]:
    """Up to n messages for one situation. Malformed items are left out."""
    from langchain_core.messages import HumanMessage, SystemMessage

    styles = "\n".join(f"{i}. {s}" for i, s in enumerate(styles_for(group, call, n), 1))
    prompt = GEN_PROMPT + "\n" + (MULTI_FORMAT if multi else SINGLE_FORMAT)
    reply = model.invoke([SystemMessage(prompt),
                          HumanMessage(f"SITUATION: {brief}\n\nNUMBER OF MESSAGES: {n}\n\nWRITING STYLES:\n{styles}")])
    items = []
    for m in _parse(str(reply.content)).get("messages") or []:
        if not _texts_ok(m):
            continue
        item = {lang: str(m[lang]).strip() for lang in LANGS}
        if multi:
            turns = m.get("history") or []
            if not turns or not all(_texts_ok(t) and t.get("role") in ("user", "assistant") for t in turns):
                continue
            item["history"] = [{"role": t["role"], **{lang: str(t[lang]).strip() for lang in LANGS}} for t in turns]
        items.append(item)
    return items[:n]


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def run_messages(model, path: Path, per_group: int | None = None,
                 on_progress: Callable[[str, int, int], None] | None = None) -> int:
    """Append messages until every situation has its count (or `per_group`, for a trial). Resumes: the count of a
    group already in the file is kept. A call that fails is skipped and retried by the next run."""
    have = Counter(r["group"] for r in read_jsonl(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with path.open("a", encoding="utf-8") as f:
        for group, routes, target, brief, multi in _situations():
            target = min(target, per_group) if per_group else target
            calls, failures = have[group] // PER_CALL, 0
            while have[group] < target and failures < 3:
                n = min(PER_CALL, target - have[group])
                try:
                    batch = generate_batch(model, group, brief, multi, calls, n)
                except Exception as exc:  # e.g. a content filter on the self-harm group: reported, not fatal
                    log.warning("Generation failed for %s: %s", group, exc)
                    batch = []
                calls += 1
                if not batch:
                    failures += 1
                    continue
                for item in batch:
                    f.write(json.dumps({"id": f"{group}:{have[group]:03d}", "group": group, "routes": list(routes),
                                        **item}, ensure_ascii=False) + "\n")
                    have[group] += 1
                    written += 1
                f.flush()
                if on_progress:
                    on_progress(group, have[group], target)
    return written


# ---------------- step 2: label ----------------
def _unit(vectors):
    import numpy as np

    v = np.asarray(vectors, dtype=np.float32)
    return v / np.clip(np.linalg.norm(v, axis=1, keepdims=True), 1e-12, None)


def drop_copies(items: list[dict], test_texts: list[str], embed: Callable[[list[str]], list],
                test_copy: float = TEST_COPY, duplicate: float = DUPLICATE) -> tuple[list[dict], Counter]:
    """Items to keep, and why the others were dropped ("test_copy", "duplicate"). Every language of an item is
    compared with every test message; for duplicates, the English text of earlier kept items."""
    if not items:
        return [], Counter()
    texts = [item[lang] for item in items for lang in LANGS]
    vecs = _unit(embed(texts + test_texts))
    mine, test = vecs[:len(texts)], vecs[len(texts):]
    near_test = (mine @ test.T).max(axis=1).reshape(len(items), len(LANGS)).max(axis=1) if len(test_texts) else None
    english = mine[0::len(LANGS)]
    kept, kept_vecs, why = [], [], Counter()
    for i, item in enumerate(items):
        if near_test is not None and near_test[i] >= test_copy:
            why["test_copy"] += 1
        elif kept_vecs and max(float(english[i] @ v) for v in kept_vecs) >= duplicate:
            why["duplicate"] += 1
        else:
            kept.append(item)
            kept_vecs.append(english[i])
    return kept, why


def history_in(item: dict, lang: str) -> list[dict]:
    return [{"role": t["role"], "content": t[lang]} for t in item.get("history") or []]


def clean_label(data: dict) -> dict | None:
    """The triage reply as Model B should write it, or None when it is unusable."""
    from medassist.graphs.prompts import RA_CUE_LABELS, ROUTES

    route, query = data.get("route"), str(data.get("search_query") or "").strip()
    if route not in ROUTES or not query:
        return None
    cues = sorted({c for c in (data.get("ra_cues") if isinstance(data.get("ra_cues"), list) else [])
                   if c in RA_CUE_LABELS})
    # No cue-count promotion: the app (graphs.chat.triage) keeps the model's route, and Model B learns the same.
    return {"route": route, "ra_cues": cues, "search_query": query, "summary": str(data.get("summary") or "").strip()}


def routes_for(item: dict) -> list[str]:
    """The routes the item's situation allows NOW (SITUATIONS may have changed since the message was written)."""
    current = {group: list(routes) for group, routes, *_ in _situations()}
    return current.get(item["group"], item["routes"])


def label_one(model, item: dict, lang: str) -> dict | None:
    """One labelled row, or None when the reply was unusable (retried next run)."""
    from medassist.graphs.chat import _content_filtered, _parse_triage, triage_messages

    item = {**item, "routes": routes_for(item)}
    msgs, _ = triage_messages(item[lang], history_in(item, lang), [])
    try:
        label, source = clean_label(_parse_triage(str(model.invoke(msgs).content))), "model"
    except Exception as exc:
        if not _content_filtered(exc):
            raise
        # Azure blocks some self-harm messages. The app treats a blocked message as an emergency, and Model B (which
        # has no such filter) must learn to do the same, so the row is kept with that decision.
        label, source = {"route": "emergency", "ra_cues": [], "search_query": item["en"], "summary": ""}, "content_filter"
    if label is None:
        return None
    return recheck({"id": f"{item['id']}:{lang}", "item_id": item["id"], "group": item["group"], "lang": lang,
                    "routes": item["routes"], "history": history_in(item, lang), "text": item[lang], "label": label,
                    "label_source": source, "prompt_sha": prompt_sha()})


def recheck(row: dict) -> dict:
    """The row checked against the situation's routes as they are NOW (no model call)."""
    routes = routes_for(row)
    route = row["label"]["route"]
    # The plan accepts false alarms but never misses, so a labeller "emergency" is kept for training even when the
    # situation did not expect one; it is counted separately in the report.
    return {**row, "routes": routes, "agree": route in routes or route == "emergency",
            "over_warn": route == "emergency" and "emergency" not in routes}


def recheck_file(path: Path) -> int:
    """Re-check every saved label against the current SITUATIONS and save; returns how many rows changed."""
    rows = read_jsonl(path)
    new = [recheck(r) for r in rows]
    changed = sum(1 for a, b in zip(rows, new) if a != b)
    if changed:
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in new), encoding="utf-8")
    return changed


def prompt_sha() -> str:
    """Which version of the triage prompt made a label: labels from an older prompt should be made again."""
    from medassist.graphs.prompts import TRIAGE_PROMPT

    return hashlib.sha256(TRIAGE_PROMPT.encode("utf-8")).hexdigest()[:12]


def run_labels(model, items: list[dict], path: Path, on_progress: Callable[[int, int], None] | None = None) -> int:
    """Append a label for every (item, language) not yet in the file. Rows made with an older triage prompt are
    removed first, so they are labelled again. Returns how many were written."""
    rows = read_jsonl(path)
    current = [r for r in rows if r.get("prompt_sha") == prompt_sha()]
    if len(current) < len(rows):
        old = path.with_name(f"{path.stem}.{rows[0].get('prompt_sha') or 'old'}.bak.jsonl")
        old.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows if r not in current),
                       encoding="utf-8")
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in current), encoding="utf-8")
        log.warning("Removed %d labels made with an older triage prompt; labelling them again", len(rows) - len(current))
    done = {r["id"] for r in current}
    todo = [(item, lang) for item in items for lang in LANGS if f"{item['id']}:{lang}" not in done]
    written = 0
    with path.open("a", encoding="utf-8") as f:
        for i, (item, lang) in enumerate(todo, 1):
            try:
                row = label_one(model, item, lang)
            except Exception as exc:
                log.warning("Labelling failed for %s:%s: %s", item["id"], lang, exc)
                row = None
            if row:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                written += 1
            if on_progress:
                on_progress(i, len(todo))
    return written


def summary(rows: list[dict]) -> dict:
    """Counts for the report: rows per route, agreement per group, and the disagreements to review."""
    by_group: dict[str, Counter] = {}
    for r in rows:
        by_group.setdefault(r["group"], Counter())["agree" if r["agree"] else "disagree"] += 1
    return {"rows": len(rows), "routes": Counter(r["label"]["route"] for r in rows),
            "langs": Counter(r["lang"] for r in rows), "by_group": by_group,
            "missed_emergencies": sum(1 for r in rows if r["routes"] == ["emergency"] and not r["agree"]),
            "content_filter": sum(1 for r in rows if r["label_source"] == "content_filter"),
            "over_warn": sum(1 for r in rows if r.get("over_warn"))}
