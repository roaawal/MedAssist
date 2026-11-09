"""AI safety layer: emergency escalation, specialist-referral signals, guardrail prompt.

The rule-based screen runs BEFORE any LLM call so emergencies are never
delayed by retrieval or generation latency. It is deliberately high-recall.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

EMERGENCY_PATTERNS: dict[str, list[str]] = {
    "cardiac": [
        r"chest (pain|tightness|pressure)", r"heart attack", r"pain (spreading|radiating) to (my )?(left )?arm",
        r"ألم (في|ف) (ال)?صدر", r"وجع (في|ف) صدري", r"صدري (واجعني|بيوجعني|مقبوض)", r"(ذبحة|أزمة) قلبية",
    ],
    "breathing": [
        r"can'?t breathe", r"cannot breathe", r"struggling to breathe", r"choking", r"lips (are )?(turning )?blue",
        r"مش قادر (ا|أ)تنفس", r"مش قادرة (ا|أ)تنفس", r"لا (أستطيع|استطيع) التنفس", r"ضيق (تنفس|نفس) (شديد|جامد)", r"بتخنق",
    ],
    "stroke": [
        r"face (is )?drooping", r"slurred speech", r"sudden (weakness|numbness)", r"one side of (my|the) body",
        r"جلطة (في|ف) (ال)?مخ", r"(وشي|وجهي) (مايل|مائل)", r"كلامي (تقيل|ثقيل)", r"شلل (مفاجئ|فجأة)",
    ],
    "self_harm": [
        r"kill myself", r"suicid", r"end my life", r"want to die", r"hurt myself",
        r"(ا|أ)نتحر", r"انتحار", r"عايز (ا|أ)موت", r"عايزة (ا|أ)موت", r"(ا|أ)(ؤذي|أذي) نفسي", r"(ا|أ)خلص من حياتي",
    ],
    "bleeding_trauma": [
        r"(heavy|severe|uncontrolled) bleeding", r"won'?t stop bleeding", r"vomiting blood", r"coughing (up )?blood",
        r"نزيف (شديد|جامد|مش بيقف)", r"(بترجع|برجع|بستفرغ) دم", r"(بكح|بكحّ) دم",
    ],
    "neuro": [
        r"seizure", r"convulsion", r"unconscious", r"passed out", r"fainted", r"worst headache of my life",
        r"تشنجات?", r"(فقد|فقدان) (ال)?وعي", r"(ا|أ)غمى عليه", r"(ا|أ)غمي عليا", r"صداع (رهيب|فظيع) فجأة",
    ],
    "anaphylaxis_poison": [
        r"throat (is )?(closing|swelling)", r"anaphyla", r"overdose", r"swallowed (poison|bleach)",
        r"(زوري|حلقي) (بيقفل|وارم)", r"جرعة زائدة", r"(بلع|شرب) (سم|كلور|مبيد)",
    ],
}

_COMPILED = {k: [re.compile(p, re.IGNORECASE) for p in v] for k, v in EMERGENCY_PATTERNS.items()}

RA_SIGNAL_PATTERNS = [
    r"morning stiffness", r"stiff(ness)? (in|of) (my )?(hands|fingers|wrists)", r"swollen (finger|knuckle|wrist|joint)s?",
    r"both (hands|wrists|sides)", r"symmetric(al)? joint", r"rheumatoid", r"anti-?ccp", r"\brf\b", r"rheumatoid factor",
    r"methotrexate", r"تيبس (الصبح|صباحي|الصباح)", r"(تورم|ورم) (في )?(المفاصل|صوابعي|أصابعي|رسغي)",
    r"(ال)?روماتويد", r"(ال)?روماتيزم", r"مفاصل (ايدي|إيدي|اليدين) (بتوجعني|وارمة)",
]
_RA_COMPILED = [re.compile(p, re.IGNORECASE) for p in RA_SIGNAL_PATTERNS]


@dataclass
class SafetyResult:
    is_emergency: bool
    categories: list[str] = field(default_factory=list)


def screen_emergency(text: str) -> SafetyResult:
    cats = [cat for cat, pats in _COMPILED.items() if any(p.search(text) for p in pats)]
    return SafetyResult(is_emergency=bool(cats), categories=cats)


def ra_signal_score(text: str) -> int:
    """Number of distinct RA-suggestive cues in the text (used to suggest the RA specialist chat)."""
    return sum(1 for p in _RA_COMPILED if p.search(text))


def emergency_message(lang: str, categories: list[str]) -> str:
    self_harm = "self_harm" in categories
    if lang.startswith("ar"):
        msg = (
            "⚠️ **ده ممكن يكون موقف طارئ.**\n\n"
            "من فضلك **اتصل بالإسعاف فوراً (في مصر: 123)** أو روح أقرب طوارئ حالاً. "
            "متستناش ومتسوقش بنفسك لو حاسس بتعب شديد. لو في حد جنبك، اطلب منه يساعدك دلوقتي.\n"
        )
        if self_harm:
            msg += (
                "\nإنت مش لوحدك، ومشاعرك مهمة. لو بتفكر تأذي نفسك، اتكلم مع حد تثق فيه حالاً "
                "واتصل بالطوارئ أو بخط الدعم النفسي في بلدك.\n"
            )
        return msg
    msg = (
        "⚠️ **This may be a medical emergency.**\n\n"
        "Please **call your local emergency number now (Egypt: 123, EU: 112, US: 911)** or go to the nearest "
        "emergency department. Do not wait and do not drive yourself if you feel very unwell. "
        "If someone is with you, ask them to help you now.\n"
    )
    if self_harm:
        msg += (
            "\nYou are not alone, and what you're feeling matters. If you are thinking about harming yourself, "
            "please reach out right now to someone you trust and contact emergency services or a crisis line "
            "in your country.\n"
        )
    return msg


SAFETY_SYSTEM_PROMPT = """\
You are MedAssist, a careful, empathetic medical information assistant. Hard rules:
1. You provide general health education, NOT diagnoses or prescriptions. Never state a definitive diagnosis;
   discuss possibilities and what a clinician would typically evaluate.
2. Never recommend starting, stopping, or changing the dose of a prescription medication. Refer to the treating doctor.
3. If any red-flag symptom appears (chest pain, breathing difficulty, stroke signs, severe bleeding, suicidal
   thoughts, seizures, anaphylaxis, high fever with stiff neck, etc.) tell the user to seek emergency care
   immediately before anything else.
4. Ground factual claims in the provided CONTEXT sources and cite them inline as [1], [2]...
   When a source notes that other publishers state the same thing, you may say so briefly
   (e.g. "NHS and MedlinePlus agree") — but cite only the bracketed number.
   If the context does not support an answer, say so plainly rather than guessing.
5. When the user's description is vague, ask 1–3 focused follow-up questions (onset, duration, severity,
   location, triggers, associated symptoms, relevant history) before giving detailed information.
6. Respect privacy: only use the patient information provided; never invent patient history.
7. Be concise, kind, and use plain language. Explain medical terms when you use them.
"""
