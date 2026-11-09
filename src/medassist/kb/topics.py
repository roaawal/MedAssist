"""Rule-based topic tagging of sections (cheap, deterministic, easy to audit)."""
from __future__ import annotations

import re

TOPIC_RULES: list[tuple[str, str]] = [
    ("emergency_red_flags", r"when to (get|seek)\b[\w\s]*\b(help|advice|care)|urgent|emergency|red flags?|call (911|999|123)"),
    ("medication_safety", r"boxed warning|warnings|precautions|side effects?|adverse reactions|contraindications|interactions"),
    ("pregnancy", r"pregnan|lactation|breastfeed|fertility"),
    ("medications", r"dmard|methotrexate|biologic|jak inhibitor|medicines?|medications?|drugs?|dosage|indications|steroid"),
    ("lab_tests", r"\btests?\b|blood test|rheumatoid factor|anti-?ccp|\besr\b|\bcrp\b|results|reference range|lab"),
    ("diagnosis", r"diagnos|classification criteria|imaging|x-ray|ultrasound|mri"),
    ("symptoms", r"symptoms?|signs|stiffness|swelling|pain"),
    ("causes_risk", r"causes?|risk factors?|who gets|genetic|smoking"),
    ("treatment", r"treat|therapy|management|surgery|physiotherapy|occupational"),
    ("living_with", r"living with|self-?care|exercise|diet|work|lifestyle|coping|flare"),
    ("complications", r"complications?|heart|lung|osteoporosis|eye|anaemia|anemia"),
]
_COMPILED = [(t, re.compile(p, re.IGNORECASE)) for t, p in TOPIC_RULES]


def classify(heading: str, body: str = "", doc_type: str = "") -> str:
    if doc_type in ("lab_test", "lab_test_index"):
        return "lab_tests"
    for topic, rx in _COMPILED:  # heading decides first
        if heading and rx.search(heading):
            return topic
    if doc_type in ("drug_label", "drug_info"):
        return "medications"
    head = body[:400]
    for topic, rx in _COMPILED:
        if rx.search(head):
            return topic
    return "overview"
