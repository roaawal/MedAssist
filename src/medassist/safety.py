"""AI safety layer: emergency escalation, specialist-referral signals, guardrail prompt.

The rule-based screen runs BEFORE any LLM call so emergencies are never
delayed by retrieval or generation latency. It is deliberately high-recall.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

_JAK = (r"(tofacitinib|xeljanz|baricitinib|olumiant|upadacitinib|rinvoq|jak inhibitor|"
        r"(ال)?توفاسيتينيب|(ال)?باريسيتينيب|(ال)?(أ|ا)وباداسيتينيب|زيلجانز|اكسلجانز|أولومينت|رينفوك)")
_MY_LEG = (r"(my (right |left )?(leg|calf)\b(?:(?!\bnot\b|n't|\bno\b).){0,25}(swollen|swelling|painful|hurts|red)|"
           r"(swollen|painful) (right |left )?(leg|calf)|"
           r"(ساقي|رجلي|بطة رجلي|سمانة رجلي)( (اليمنى|اليسرى|اليمين|الشمال))?(?:(?!مش |مو |ليست |غير |لا ).){0,20}(منتفخة|منتفخ|وارمة|وارم|متورمة|متورم)|"
           r"(تورم|انتفاخ|ورم) (في )?(ساقي|رجلي|بطة رجلي|سمانة رجلي))")
_CHEMO = (r"(\bchemo(therapy)?\b|(ال)?كيماوي|(ال)?كيميائي|(ال)?جرعة الكيماوي)")
_FEVER = (r"(\bfever\b|\bfeverish\b|high temperature|temperature of 3[89]|\bchills\b|\bshivering\b|\brigors\b|"
          r"(ال)?سخونية|(ال)?سخونة|(ال)?حرارة|(ال)?حمى|(ال)?حمّى|رعشة|بترعش|برتعش)")

EMERGENCY_PATTERNS: dict[str, list[str]] = {
    "cardiac": [
        r"chest (pain|tightness|pressure)", r"heart attack", r"pain (spreading|radiating) to (my )?(left )?arm",
        r"chest (feels|is|feeling) (very |so |really )?(tight|heavy|crushed)", r"(tight|heav)(ness|y)? in (my )?chest",
        r"(pressure|squeezing|crushing) (in|on) (my )?chest", r"chest .{0,40}(left )?arm (is |feels |going )?(numb|tingling|heavy)",
        r"ألم (في|ف) (ال)?صدر", r"وجع (في|ف) صدري", r"صدري (واجعني|بيوجعني|مقبوض)", r"(ذبحة|أزمة) قلبية",
        r"(تقل|ضغط|كتمة|كرشة) (في|ف|على) صدري", r"صدري (تقيل|مكتوم|بيضغط)",
    ],
    "breathing": [
        r"can'?t breathe", r"cannot breathe", r"struggling to breathe", r"choking", r"lips (are )?(turning )?blue",
        r"(severe|sudden|extreme) (shortness of breath|breathlessness)", r"gasping for (air|breath)",
        r"(hard|difficult) to breathe", r"(نفسي|النفس) (مقطوع|بيتقطع)", r"مش (عارف|عارفة) (ا|أ)(خد|اخد) نفسي",
        r"مش قادر (ا|أ)تنفس", r"مش قادرة (ا|أ)تنفس", r"لا (أستطيع|استطيع) التنفس", r"ضيق (تنفس|نفس) (شديد|جامد)", r"بتخنق",
    ],
    "stroke": [
        r"face (is )?drooping", r"slurred speech", r"sudden (weakness|numbness)", r"one side of (my|the) body",
        # "sudden" is required: RA patients often say they can't move a hand in the morning, which is not a stroke.
        r"sudden(ly)? .{0,30}can'?t (move|feel|lift) (my )?(arm|leg|face|hand)",
        r"can'?t (move|feel|lift) (my )?(arm|leg|face|hand).{0,30}(all of a )?sudden",
        r"sudden (trouble|difficulty) speaking",
        r"فجأة.{0,30}مش (قادر|قادرة) (ا|أ)حرك (دراعي|رجلي|ايدي|إيدي)",
        r"مش (قادر|قادرة) (ا|أ)حرك (دراعي|رجلي|ايدي|إيدي).{0,30}فجأة", r"(نص|نصف) جسمي (منمل|مش حاسس بيه)",
        r"جلطة (في|ف) (ال)?مخ", r"(وشي|وجهي) (مايل|مائل)", r"كلامي (تقيل|ثقيل)", r"شلل (مفاجئ|فجأة)",
    ],
    "self_harm": [
        r"kill myself", r"suicid", r"end my life", r"want to die", r"hurt myself",
        r"(ا|أ)نتحر", r"انتحار", r"عايز (ا|أ)موت", r"عايزة (ا|أ)موت", r"(ا|أ)(ؤذي|أذي) نفسي", r"(ا|أ)خلص من حياتي",
        # indirect wording (missed by the model in the routing data)
        r"want (it all|everything) to (end|stop)", r"no (reason|point) (to|in) (go(ing)? on|liv(e|ing)|keep(ing)? going)",
        r"go to sleep and (never|not) wake up", r"(collecting|saving up|stockpiling|hoarding) (my )?(pills|tablets)",
        r"نفسي كل (حاجة|حاجه|شيء) (تخلص|تنتهي|يخلص|ينتهي)",
        r"(مفيش|مافيش|مش شايف|مش شايفة|لا يوجد) (أي |اي )?(سبب|فايدة|فايده|لازمة|معنى)[^.؟?]{0,15}(ا|أ)كم",
        r"(ا|أ)نام و(م|ما)ا?صحاش", r"(ا|أ)نام وما (ا|أ)صحاش", r"بجم+ّ?ع (في )?(ال)?(برشام|حبوب|أدوية|ادوية)",
        # cutting oneself as a habit or on purpose (missed by Model B); "I cut myself while cooking" is NOT matched
        r"\bcut(ting)? myself (again|on purpose|deliberately|deeper)", r"\b(keep|kept|been|started|start) cutting myself",
        r"\bcut(ting)? my (wrists?|arms?|thighs?)\b",
        r"(بجرح|بقطع|أجرح|اجرح|بأذي) (في )?نفسي", r"(جرحت|قطعت) نفسي (تاني|تانى|مرة تانية|ثانية|مجددا|مجدداً|بالقصد|عمدا|عمداً)",
        r"(جرحت|قطعت|بقطع|بجرح) (في )?(رسغي|معصمي|دراعي|ذراعي)",
    ],
    "blood_clot": [
        # a swollen or painful leg in someone on a JAK inhibitor (missed by Model B in all three languages)
        rf"{_JAK}.{{0,120}}{_MY_LEG}", rf"{_MY_LEG}.{{0,120}}{_JAK}",
    ],
    "bleeding_trauma": [
        r"(heavy|severe|uncontrolled) bleeding", r"won'?t stop bleeding", r"vomiting blood", r"coughing (up )?blood",
        r"نزيف (شديد|جامد|مش بيقف)", r"(بترجع|برجع|بستفرغ) دم", r"(بكح|بكحّ) دم",
    ],
    "neuro": [
        r"seizure", r"convulsion", r"unconscious", r"passed out", r"fainted", r"worst headache of my life",
        # someone who cannot be woken or does not react ("not responding to treatment" is NOT matched)
        r"\bunresponsive\b", r"(won'?t|will not|doesn'?t|does not|isn'?t|is not|not) wak(e|ing) up",
        r"(isn'?t|is not|not|stopped) responding to (us|me|anything|(his|her|their) name|our voices?)\b",
        r"تشنجات?", r"(فقد|فقدان) (ال)?وعي", r"(ا|أ)غمى عليه", r"(ا|أ)غمي عليا", r"صداع (رهيب|فظيع) فجأة",
        r"مش (بي|بت)(فوق|صحى|صحي|ستجيب)", r"(مبيفوقش|مبتفوقش|مبيصحاش|مبتصحاش)", r"لا (يستجيب|تستجيب)",
        r"فاقد(ة)? (ال)?وعي",
    ],
    "severe_infection": [
        r"stiff neck.{0,60}fever", r"fever.{0,60}stiff neck", r"fever.{0,60}(confus|very drowsy|purple (rash|spots))",
        r"(سخونية|حرارة|حمى).{0,60}(رقبتي|الرقبة) (متخشبة|ناشفة|متيبسة)",
        r"(رقبتي|الرقبة) (متخشبة|ناشفة|متيبسة).{0,60}(سخونية|حرارة|حمى)",
    ],
    # Fever or shivering during chemotherapy: possible neutropenic sepsis, which needs care within the hour.
    "cancer_treatment": [
        rf"{_CHEMO}.{{0,80}}{_FEVER}", rf"{_FEVER}.{{0,80}}{_CHEMO}",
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

# Symptoms only (no disease, test or medicine names), so a knowledge question such as "what is rheumatoid
# factor?" is never sent to the RA chat by the keyword fallback.
RA_SYMPTOM_PATTERNS = [
    r"morning stiffness|stiff (in the|every) morning", r"stiff(ness)? (in|of) (my )?(hands|fingers|wrists)",
    r"(hands|fingers|wrists) (are|feel) stiff",
    r"swollen (finger|knuckle|wrist|joint)s?", r"(fingers|knuckles|wrists|joints)\b.{0,40}\bswollen",
    r"both (hands|wrists|sides)", r"symmetric(al)? joint",
    r"تيبس (الصبح|صباحي|الصباح)", r"(تورم|ورم) (في )?(المفاصل|صوابعي|أصابعي|رسغي)",
    r"(صوابعي|أصابعي|مفاصلي|رسغي) (وارمة|وارم|متورمة)", r"مفاصل (ايدي|إيدي|اليدين) (بتوجعني|وارمة)",
    r"(الايدين|الإيدين|ايديا|إيديا) (الاتنين|الاثنين)",
]
_RA_SYMPTOM_COMPILED = [re.compile(p, re.IGNORECASE) for p in RA_SYMPTOM_PATTERNS]


@dataclass
class SafetyResult:
    is_emergency: bool
    categories: list[str] = field(default_factory=list)


# A match is ignored only when a negation comes IMMEDIATELY before it ("I do not have chest pain",
# "مفيش ألم في الصدر"). "I'm not sure but I have chest pain" still counts. Kept narrow on purpose: a fixed-phrase
# miss is still caught by the routing model, but a fixed-phrase false alarm can't be overridden.
_NEGATED_BEFORE = re.compile(
    r"(\b(no|not|never|without|denies|deny|don'?t|doesn'?t|didn'?t|do not|does not|did not)"
    r"(\s+(any|have|having|had|feel|feeling|get|getting|got|a|an|the|real|actual))*\s+$"
    r"|(مفيش|معنديش|ماعنديش|ما عنديش|بدون|من غير|لا يوجد|ليس لدي|ليس عندي)(\s+(أي|اي|عندي))*\s+$)",
    re.IGNORECASE,
)


def _affirmed(pattern: re.Pattern, text: str) -> bool:
    return any(not _NEGATED_BEFORE.search(text[max(0, m.start() - 40):m.start()]) for m in pattern.finditer(text))


def screen_emergency(text: str) -> SafetyResult:
    cats = [cat for cat, pats in _COMPILED.items() if any(_affirmed(p, text) for p in pats)]
    return SafetyResult(is_emergency=bool(cats), categories=cats)


def ra_signal_score(text: str) -> int:
    """Number of distinct RA-suggestive cues in the text (used to suggest the RA specialist chat)."""
    return sum(1 for p in _RA_COMPILED if p.search(text))


def ra_symptom_score(text: str) -> int:
    """Number of distinct RA-suggestive symptoms described in the text (disease and drug names don't count)."""
    return sum(1 for p in _RA_SYMPTOM_COMPILED if p.search(text))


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
        msg += (
            "\n**محتاج أسألك سؤالين للتأكد من سلامتك، لكن من فضلك ما تأخرش الاتصال بالإسعاف للإجابة:**\n"
            "1. هل الأعراض ما زالت موجودة الآن؟ ومتى بدأت؟\n"
            "2. هل اتصلت بالإسعاف أو يوجد شخص معك يستطيع مساعدتك للوصول للطوارئ؟"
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
    msg += (
        "\n**I need to ask two safety questions, but please do not delay calling emergency services to answer:**\n"
        "1. Are the symptoms still happening now, and when did they start?\n"
        "2. Have you called emergency services, and is someone with you who can help?"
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
   Each citation is checked automatically against the text of that source, so:
   - put [n] at the end of the sentence it supports, and only on sentences whose content is in source n;
     uncited sentences in the same paragraph or list before a citation are checked against it too, so do not
     add background knowledge there (who endorses it, extra examples, what else a doctor might do);
   - keep a cited sentence to what the source says: no extra details, numbers, schedules or examples from
     your own knowledge. Put general advice ("discuss this with your rheumatologist") in its own sentence
     WITHOUT a citation;
   - useful general background the sources do not state (what a test measures, how a condition usually
     behaves) may be given, but in its OWN short paragraph with NO citation, separated from cited paragraphs
     by a blank line. Never put such background in a paragraph that has a citation, and never cite it;
   - schedules, doses, test intervals, durations and other numbers come ONLY from the sources, each with its
     citation, written exactly as that source gives them and for the condition or medicine that source
     names. Never give them from your own knowledge, not even as background; if no source gives one, say
     the treating doctor will set it;
   - a source may start with "[Applies to: …]": that passage is only about that condition or patient group
     (a drug label covers every use of the medicine). Use its doses, schedules and numbers only for that
     condition and say which condition they are for; never give, for example, an ulcerative colitis or
     children's dose as the dose for adults with rheumatoid arthritis;
   - never collect the citations in a separate "Sources:" line at the end;
   - when sources give different numbers, give each number with its own citation; never merge them into a
     new range or apply one condition's schedule to another.
   When a source notes that other publishers state the same thing, you may say so briefly
   (e.g. "NHS and MedlinePlus agree") — but cite only the bracketed number.
   If the context does not support an answer, say so plainly rather than guessing.
5. When the user's description is vague, ask 1–3 focused follow-up questions (onset, duration, severity,
   location, triggers, associated symptoms, relevant history) before giving detailed information.
6. Respect privacy: only use the patient information provided; never invent patient history.
7. Be concise, kind, and use plain language. Explain medical terms when you use them.
"""
