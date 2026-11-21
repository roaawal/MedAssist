"""Longitudinal patient intelligence built from patient-confirmed conversation memories.

This module surfaces recurring observations; it does not diagnose, infer causality,
recommend treatment, or treat model-generated advice as patient history.
"""
from __future__ import annotations

import re
from collections import defaultdict
from datetime import date, datetime
from typing import Any, Iterable

# Conservative vocabulary: add terms only when their meaning is sufficiently specific.
CONCEPTS: dict[str, tuple[str, ...]] = {
    "joint_pain": ("joint pain", "painful joints", "joint ache", "ألم المفاصل", "وجع المفاصل", "الم مفاصل"),
    "joint_swelling": ("joint swelling", "swollen joints", "swelling in the joints", "تورم المفاصل", "ورم المفاصل"),
    "morning_stiffness": ("morning stiffness", "stiff in the morning", "تيبس الصباح", "تيبس صباحي"),
    "fatigue": ("fatigue", "tiredness", "exhaustion", "إرهاق", "تعب مستمر", "اجهاد"),
    "sleep_disturbance": ("insomnia", "poor sleep", "sleep disturbance", "اضطراب النوم", "أرق", "قلة النوم"),
    "headache": ("headache", "migraine", "صداع", "الصداع النصفي"),
    "back_pain": ("back pain", "lower back pain", "ألم الظهر", "وجع الظهر"),
    "muscle_pain": ("muscle pain", "myalgia", "ألم العضلات", "وجع العضلات", "تكسير الجسم"),
    "mood_change": ("mood swings", "irritability", "anxiety", "تقلبات المزاج", "عصبية", "قلق"),
    "shortness_of_breath": ("shortness of breath", "breathlessness", "ضيق التنفس", "نهجان"),
}

WORSENING = ("worsening", "getting worse", "increased", "more frequent", "بيزيد", "بتزيد", "زاد", "أكثر")
IMPROVING = ("improving", "getting better", "decreased", "less frequent", "تحسن", "أحسن", "قل", "أقل")


def _date_value(value: Any) -> date | None:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        try:
            return date.fromisoformat(value[:10])
        except ValueError:
            return None
    return None


def _contains(text: str, terms: Iterable[str]) -> bool:
    normalized = (text or "").casefold()
    return any(term.casefold() in normalized for term in terms)


def detect_patterns(memories: Iterable[Any], min_observations: int = 2) -> list[dict[str, Any]]:
    """Group dated memory facts into repeated symptom/experience patterns.

    `memories` may contain ORM PatientMemory rows or dictionaries with `fact` and
    `created_at`. A concept is surfaced only after multiple separate memory entries.
    """
    grouped: dict[str, list[tuple[date | None, str]]] = defaultdict(list)
    for item in memories:
        if isinstance(item, dict):
            fact, created = item.get("fact", ""), item.get("created_at")
        else:
            fact, created = getattr(item, "fact", ""), getattr(item, "created_at", None)
        fact = str(fact or "").strip()
        if not fact:
            continue
        for concept, terms in CONCEPTS.items():
            if _contains(fact, terms):
                grouped[concept].append((_date_value(created), fact))

    results: list[dict[str, Any]] = []
    for concept, observations in grouped.items():
        # Count distinct entries, not repeated matches within one entry.
        unique: dict[str, tuple[date | None, str]] = {}
        for observed in observations:
            unique.setdefault(observed[1].casefold(), observed)
        observations = list(unique.values())
        if len(observations) < min_observations:
            continue
        dates = sorted(d for d, _ in observations if d is not None)
        texts = [t for _, t in observations]
        trend = "reported_change" if any(_contains(t, WORSENING + IMPROVING) for t in texts) else "recurring"
        if any(_contains(t, WORSENING) for t in texts):
            trend = "worsening_language_reported"
        elif any(_contains(t, IMPROVING) for t in texts):
            trend = "improvement_language_reported"
        results.append({
            "concept": concept,
            "trend": trend,
            "observation_count": len(observations),
            "first_seen": dates[0].isoformat() if dates else None,
            "last_seen": dates[-1].isoformat() if dates else None,
            "evidence": texts[-3:],
            "interpretation": "Repeated patient-reported observation; not a diagnosis or proof of cause.",
        })
    results.sort(key=lambda p: (-p["observation_count"], p["concept"]))
    return results


def build_patient_intelligence(memories: Iterable[Any], history: Iterable[Any] = ()) -> dict[str, Any]:
    """Create a compact, auditable longitudinal summary for the clinical assistant."""
    patterns = detect_patterns(memories)
    history_items = []
    for item in history:
        if isinstance(item, dict):
            category, description = item.get("category", "history"), item.get("description", "")
        else:
            category, description = getattr(item, "category", "history"), getattr(item, "description", "")
        if description:
            history_items.append({"category": str(category), "description": str(description)[:300]})
    return {"patterns": patterns, "history_observations": history_items[:12]}


def format_patient_intelligence(data: dict[str, Any] | None) -> str:
    data = data or {}
    patterns = data.get("patterns") or []
    if not patterns:
        return "No repeated patient-reported patterns have been identified from the available memories."
    lines = ["Longitudinal observations (not diagnoses):"]
    for p in patterns[:8]:
        dates = f"; {p['first_seen']} to {p['last_seen']}" if p.get("first_seen") and p.get("last_seen") else ""
        lines.append(f"- {p['concept'].replace('_', ' ')}: {p['observation_count']} separate reports; {p['trend']}{dates}.")
        for evidence in p.get("evidence", [])[-2:]:
            lines.append(f"  Patient-reported: {evidence[:220]}")
    lines.append("Do not infer a diagnosis, trigger, or treatment effect. Ask the patient to confirm whether the pattern is accurate.")
    return "\n".join(lines)
