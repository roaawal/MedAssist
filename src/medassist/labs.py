"""Lab values: standard test names, reading numbers and ranges, and the patient's time series.

Reports name the same test many ways ("C-Reactive Protein", "CRP (quantitative)", "بروتين سي التفاعلي"). Each value
read from a report is matched to a standard code so results from different labs line up on one chart and the
RA evidence summary can find them. Unknown tests are still stored, with test_code = None.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from medassist.db.models import LabResult


@dataclass(frozen=True)
class TestInfo:
    code: str
    en: str
    ar: str
    group: str                 # ra_antibodies | inflammation | liver | kidney | blood_count | other
    aliases: tuple[str, ...]
    default_upper: float | None = None   # used only when the report shows no reference range
    default_unit: str = ""


TESTS: tuple[TestInfo, ...] = (
    TestInfo("anti_ccp", "Anti-CCP (ACPA)", "الأجسام المضادة للسيترولين (Anti-CCP)", "ra_antibodies",
             ("anti-ccp", "anti ccp", "anticcp", "acpa", "cyclic citrullinated", "citrullinated peptide",
              "ccp antibod", "ccp ab", "مضاد السيترولين", "سيترولين"), 20, "U/mL"),
    TestInfo("rf", "Rheumatoid factor (RF)", "عامل الروماتويد (RF)", "ra_antibodies",
             ("rheumatoid factor", "rf ", "r.f", "ra factor", "ra test", "عامل الروماتويد", "عامل روماتويدي"), 14, "IU/mL"),
    TestInfo("crp", "C-reactive protein (CRP)", "البروتين التفاعلي سي (CRP)", "inflammation",
             ("c-reactive", "c reactive", "crp", "hs-crp", "بروتين سي", "البروتين التفاعلي"), 5, "mg/L"),
    TestInfo("esr", "ESR (sedimentation rate)", "سرعة الترسيب (ESR)", "inflammation",
             ("esr", "sedimentation", "sed rate", "westergren", "سرعة الترسيب", "سرعة ترسيب"), 20, "mm/h"),
    TestInfo("ana", "ANA", "الأجسام المضادة للنواة (ANA)", "ra_antibodies",
             ("antinuclear", "ana ", "a.n.a", "مضادة للنواة"), None),
    TestInfo("alt", "ALT (liver)", "إنزيم الكبد ALT", "liver",
             ("alt", "sgpt", "alanine aminotransferase", "alanine transaminase"), 40, "U/L"),
    TestInfo("ast", "AST (liver)", "إنزيم الكبد AST", "liver",
             ("ast", "sgot", "aspartate aminotransferase", "aspartate transaminase"), 40, "U/L"),
    TestInfo("creatinine", "Creatinine (kidney)", "الكرياتينين (الكلى)", "kidney",
             ("creatinine", "creat", "s.creat", "كرياتينين"), 1.2, "mg/dL"),
    TestInfo("egfr", "eGFR (kidney)", "معدل الترشيح الكبيبي (eGFR)", "kidney",
             ("egfr", "glomerular filtration"), None, "mL/min/1.73m²"),
    TestInfo("hemoglobin", "Haemoglobin", "الهيموجلوبين", "blood_count",
             ("hemoglobin", "haemoglobin", "hgb", "hb", "هيموجلوبين"), None, "g/dL"),
    TestInfo("wbc", "White blood cells", "كرات الدم البيضاء", "blood_count",
             ("wbc", "white blood cell", "white cell count", "leukocyte", "tlc", "total leucocyte", "كرات الدم البيضاء"),
             11, "×10⁹/L"),
    TestInfo("neutrophils", "Neutrophils", "الخلايا المتعادلة", "blood_count",
             ("neutrophil", "neut", "granulocytes"), None),
    TestInfo("platelets", "Platelets", "الصفائح الدموية", "blood_count",
             ("platelet", "plt", "صفائح"), 450, "×10⁹/L"),
    TestInfo("uric_acid", "Uric acid", "حمض اليوريك", "other", ("uric acid", "urate", "حمض اليوريك"), 7, "mg/dL"),
)
BY_CODE = {t.code: t for t in TESTS}


# Rows that mention a test but are a different measurement: "BUN / Creatinine ratio", "eGFR category",
# "Creatinine clearance", urine creatinine. They keep their own name and are never filed under the test.
_DERIVED = re.compile(r"ratio|category|stage|clearance|index|urine|نسبة|بول|فئة|مرحلة")


def match_test(name: str) -> str | None:
    """Standard code for a test name as written on a report, or None."""
    n = " " + re.sub(r"[\s_]+", " ", name.lower()).strip() + " "
    if _DERIVED.search(n):
        return None
    for test in TESTS:
        for alias in test.aliases:
            a = alias.strip()
            if len(a) <= 4:  # short names (crp, esr, alt, hb, rf) must stand alone, not sit inside another word
                if re.search(rf"(?<![a-z]){re.escape(a)}(?![a-z])", n):
                    return test.code
            elif a in n:
                return test.code
    return None


_ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩٫٬", "0123456789.,")
_NUMBER = re.compile(r"[-+]?\d+(?:[.,]\d+)?")


def parse_number(text: str | float | int | None) -> float | None:
    """'12.5' → 12.5, '<0.5' → 0.5, '١٢٫٥' → 12.5, 'Negative' → None."""
    if text is None:
        return None
    if isinstance(text, (int, float)):
        return float(text)
    m = _NUMBER.search(str(text).translate(_ARABIC_DIGITS).replace(" ", ""))
    return float(m.group().replace(",", ".")) if m else None


def parse_range(text: str) -> tuple[float | None, float | None]:
    """'0 - 5' → (0, 5); '< 20' → (None, 20); '> 60' → (60, None); '' → (None, None)."""
    t = (text or "").translate(_ARABIC_DIGITS).replace(",", ".")
    nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", t)]  # dashes are separators, never minus signs
    if "<" in t or "up to" in t.lower() or "حتى" in t or "أقل" in t:
        return None, (nums[0] if nums else None)
    if ">" in t or "أكثر" in t:
        return (nums[0] if nums else None), None
    if len(nums) >= 2:
        return min(nums[:2]), max(nums[:2])
    return None, None


def upper_limit(code: str | None, reference_range: str) -> tuple[float | None, bool]:
    """(upper limit of normal, whether it came from the report itself rather than a standard default)."""
    _, hi = parse_range(reference_range)
    if hi is not None:
        return hi, True
    info = BY_CODE.get(code or "")
    return (info.default_upper if info else None), False


_POSITIVE = re.compile(r"\b(positive|reactive|detected)\b|إيجابي|ايجابي|موجب", re.I)
_NEGATIVE = re.compile(r"\b(negative|non-?reactive|not detected)\b|سلبي|سالب", re.I)


def compute_flag(value_text: str, value_num: float | None, reference_range: str, code: str | None = None,
                 model_flag: str = "unknown") -> str:
    """high | low | normal | unknown, from the numbers when possible, otherwise from words or the report's own flag."""
    if _NEGATIVE.search(value_text or ""):
        return "normal"
    if _POSITIVE.search(value_text or ""):
        return "high"
    lo, hi = parse_range(reference_range)
    if value_num is not None and (lo is not None or hi is not None):
        if hi is not None and value_num > hi:
            return "high"
        if lo is not None and value_num < lo:
            return "low"
        return "normal"
    flag = (model_flag or "unknown").lower()
    return flag if flag in ("high", "low", "normal") else "unknown"


def parse_date(text: str | None) -> date | None:
    if not text:
        return None
    t = str(text).translate(_ARABIC_DIGITS).strip()
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y", "%Y/%m/%d", "%d/%m/%y"):
        try:
            return datetime.strptime(t[:10], fmt).date()
        except ValueError:
            continue
    return None


def normalise_row(row: dict, fallback_date: date | None = None) -> dict:
    """A value as read by the model → the fields stored in LabResult (also what the patient confirms)."""
    name = str(row.get("test") or row.get("test_name") or "").strip()
    value_text = str(row.get("value") if row.get("value") is not None else row.get("value_text") or "").strip()
    code = row.get("test_code") or match_test(name)
    num = parse_number(value_text)
    rng = str(row.get("reference_range") or "").strip()
    return {
        "test_code": code,
        "test_name": name,
        "value_text": value_text,
        "value_num": num,
        "unit": str(row.get("unit") or "").strip(),
        "reference_range": rng,
        "flag": compute_flag(value_text, num, rng, code, str(row.get("flag") or "unknown")),
        "taken_on": parse_date(row.get("date") or row.get("taken_on")) or fallback_date,
    }


# ---------- storage ----------
def save_confirmed(db: Session, patient_id: int, document_id: int | None, rows: list[dict],
                   fallback_date: date | None = None) -> list[LabResult]:
    """Store the rows the patient confirmed. Replaces earlier rows from the same document (re-confirming)."""
    if document_id is not None:
        for old in db.scalars(select(LabResult).where(LabResult.patient_id == patient_id,
                                                      LabResult.document_id == document_id)):
            db.delete(old)
    saved = []
    for row in rows:
        data = normalise_row(row, fallback_date)
        if not data["test_name"] or not data["value_text"]:
            continue
        result = LabResult(patient_id=patient_id, document_id=document_id, **data)
        db.add(result)
        saved.append(result)
    db.flush()
    return saved


def history(db: Session, patient_id: int) -> list[LabResult]:
    """All confirmed values, oldest first."""
    rows = db.scalars(select(LabResult).where(LabResult.patient_id == patient_id)).all()
    for r in rows:  # repair rows filed before ratios/categories were excluded (saved when the session commits)
        if r.test_code and _DERIVED.search(r.test_name.lower()):
            r.test_code = None
    return sorted(rows, key=lambda r: (r.taken_on or r.created_at.date(), r.id))


def latest_by_code(results: list[LabResult]) -> dict[str, LabResult]:
    """Most recent value of each standard test."""
    out: dict[str, LabResult] = {}
    for r in results:  # oldest first, so later ones win
        if r.test_code:
            out[r.test_code] = r
    return out


def _creatinine_mg_dl(value: float, unit: str) -> float:
    u = (unit or "").lower().replace("µ", "u").replace("μ", "u")
    if "mol" in u:
        return value / 88.4
    if "mg/l" in u:
        return value / 10
    if not u and value > 20:  # no unit: numbers this large are almost certainly µmol/L
        return value / 88.4
    return value


def consistency_notes(rows) -> list[str]:
    """Values that cannot both be right, most likely a misread digit or unit. English, for the prompt and the UI.

    `rows` are LabResult objects or normalised dicts. Only checks what the numbers alone can show.
    """
    def get(r, k):
        return r.get(k) if isinstance(r, dict) else getattr(r, k, None)

    latest: dict[str, object] = {}
    for r in rows:
        code = get(r, "test_code") or match_test(str(get(r, "test_name") or ""))
        if code:
            latest[code] = r
    notes = []
    creat, egfr = latest.get("creatinine"), latest.get("egfr")
    c_num = parse_number(get(creat, "value_text")) if creat is not None else None
    e_num = parse_number(get(egfr, "value_text")) if egfr is not None else None
    if c_num is not None and e_num is not None:
        mg = _creatinine_mg_dl(c_num, str(get(creat, "unit") or ""))
        if (e_num >= 90 and mg > 1.5) or (e_num < 30 and mg < 1.0):
            notes.append(f"Creatinine {get(creat, 'value_text')} {get(creat, 'unit') or '(no unit)'} and eGFR "
                         f"{get(egfr, 'value_text')} do not fit together; one of them was probably misread "
                         "(a digit, decimal point or unit). Check both against the paper report.")
    return notes


def label(code: str | None, name: str, lang: str) -> str:
    info = BY_CODE.get(code or "")
    if not info:
        return name
    return info.en if lang == "en" else info.ar
