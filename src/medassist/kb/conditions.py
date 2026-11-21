"""Which condition (or patient group) a part of a drug label is about.

A drug label covers every use of the medicine: the dose for rheumatoid arthritis sits next to the dose for ulcerative
colitis or for children. The label says which in its subsection titles ("2.5 Recommended Dosage in Adults with
Ulcerative Colitis"), and the chunker (kb/chunking.py) adds one line to each chunk under such a heading:

    [Applies to: ulcerative colitis]

so the answer writer does not give one condition's dose for another (safety.py tells it how to read the line).
"""
from __future__ import annotations

import re

# Patient groups and conditions named in drug-label headings.
CONDITION_RULES: list[tuple[str, str]] = [
    ("children", r"\bpediatric|\bpaediatric|\bchildren\b"),
    ("systemic juvenile idiopathic arthritis", r"systemic juvenile idiopathic arthritis|\bsJIA\b"),
    ("polyarticular juvenile idiopathic arthritis",
     r"polyarticular[\w\s-]*juvenile idiopathic arthritis|\bp(?:c)?JIA\b"),
    ("juvenile idiopathic arthritis", r"juvenile idiopathic arthritis|juvenile rheumatoid arthritis|\bJIA\b"),
    ("rheumatoid arthritis", r"(?<!juvenile )rheumatoid arthritis"),
    ("psoriatic arthritis", r"psoriatic arthritis"),
    ("ankylosing spondylitis / axial spondyloarthritis",
     r"ankylosing spondylitis|axial spondyloarthritis|\bnr-axSpA\b"),
    ("ulcerative colitis", r"ulcerative colitis"),
    ("Crohn's disease", r"crohn"),
    ("plaque psoriasis", r"plaque psoriasis|\bpsoriasis\b"),
    ("hidradenitis suppurativa", r"hidradenitis suppurativa"),
    ("uveitis", r"uveitis"),
    ("giant cell arteritis", r"giant cell arteritis"),
    ("systemic sclerosis lung disease", r"systemic sclerosis"),
    ("cytokine release syndrome", r"cytokine release syndrome"),
    ("COVID-19", r"covid"),
    ("granulomatosis with polyangiitis / microscopic polyangiitis",
     r"granulomatosis with polyangiitis|microscopic polyangiitis|\bGPA\b|\bMPA\b"),
    ("pemphigus vulgaris", r"pemphigus"),
    ("lupus", r"lupus"),
    ("malaria", r"malaria"),
    ("cancer", r"neoplastic|lymphoma|leuk(?:a)?emia|cancer|carcinoma|mycosis fungoides|\bNHL\b|\bCLL\b"),
]
_COMPILED = [(name, re.compile(rx, re.IGNORECASE)) for name, rx in CONDITION_RULES]


def conditions_in(*headings: str) -> list[str]:
    """Conditions named in the headings, in rule order. A specific kind of juvenile arthritis hides the general one."""
    found = [name for name, rx in _COMPILED if any(rx.search(h or "") for h in headings)]
    if any(n.endswith("juvenile idiopathic arthritis") and n != "juvenile idiopathic arthritis" for n in found):
        found = [n for n in found if n != "juvenile idiopathic arthritis"]
    return found


def applies_to_line(conditions: list[str]) -> str:
    """The line added under a chunk's heading, or "" when the chunk is not about a particular condition."""
    return f"[Applies to: {', '.join(conditions)}]" if conditions else ""
