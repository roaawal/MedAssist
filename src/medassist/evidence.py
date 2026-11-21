"""RA evidence summary and ACR/EULAR 2010 score, computed by fixed rules (no model call).

The patient sees three lists: what points toward RA, what points away, and what is missing. Never a verdict.
The ACR/EULAR 2010 classification score goes only into the doctor report: the criteria are for classifying
patients in studies, need a clinician's joint examination, and are not a diagnosis.

Inputs: confirmed lab values, the RA cues noted in the chats, the latest joint map, and findings read from
written radiology reports.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from sqlalchemy import select
from sqlalchemy.orm import Session

from medassist import labs as lab_mod
from medassist.db.models import Conversation, Document, DocumentKind, JointMapEntry, LabResult, Message

LARGE_JOINTS = {"shoulder", "elbow", "hip", "knee", "ankle"}


def joint_size(site: str) -> str | None:
    """'small' | 'large' | None (not counted). ACR/EULAR: wrists, MCP, PIP, thumb IP and MTP 2-5 are small joints;
    the first MTP is excluded."""
    parts = site.split("_")
    if parts[0] in LARGE_JOINTS:
        return "large"
    if parts[0] == "wrist" or parts[0] == "hand":
        return "small"
    if parts[0] == "foot":
        return None if parts[-1] == "1" else "small"
    return None


@dataclass
class Facts:
    labs: dict[str, LabResult] = field(default_factory=dict)       # latest confirmed value per standard test
    cues: set[str] = field(default_factory=set)
    marks: dict[str, list[str]] = field(default_factory=dict)
    findings: list[dict] = field(default_factory=list)              # from radiology reports, with "date"
    unconfirmed_lab_documents: int = 0


def gather(db: Session, patient_id: int) -> Facts:
    facts = Facts(labs=lab_mod.latest_by_code(lab_mod.history(db, patient_id)))
    flags = db.scalars(select(Message.flags).join(Conversation).where(Conversation.patient_id == patient_id))
    facts.cues = {c for f in flags if f for c in f.get("ra_cues", [])}
    entry = db.scalars(select(JointMapEntry).where(JointMapEntry.patient_id == patient_id)
                       .order_by(JointMapEntry.created_at.desc(), JointMapEntry.id.desc())).first()
    facts.marks = dict(entry.marks) if entry else {}
    for d in db.scalars(select(Document).where(Document.patient_id == patient_id)):
        data = d.extracted_data or {}
        if d.kind == DocumentKind.lab_report and data.get("labs") and not data.get("labs_confirmed"):
            facts.unconfirmed_lab_documents += 1
        for f in (data.get("radiology") or {}).get("findings", []):
            facts.findings.append(dict(f, date=f"{d.uploaded_at:%Y-%m-%d}"))
    return facts


# ---------------- evidence summary (patient) ----------------
TEXT = {
    "anti_ccp_pos": ("Anti-CCP is positive", "تحليل Anti-CCP إيجابي"),
    "rf_pos": ("Rheumatoid factor (RF) is positive", "عامل الروماتويد (RF) إيجابي"),
    "inflammation_raised": ("An inflammation marker (CRP or ESR) is raised", "أحد مؤشرات الالتهاب (CRP أو ESR) مرتفع"),
    "small_joints": ("Swelling or pain marked in {n} small joints (hands, wrists or feet)",
                     "تم تحديد تورم أو ألم في {n} من المفاصل الصغيرة (اليدين أو الرسغين أو القدمين)"),
    "both_sides": ("The same joints are affected on both sides", "نفس المفاصل متأثرة في الجانبين"),
    "duration": ("Symptoms have lasted 6 weeks or more", "الأعراض مستمرة منذ 6 أسابيع أو أكثر"),
    "stiffness": ("Morning stiffness lasting 30 minutes or more", "تيبس صباحي يستمر 30 دقيقة أو أكثر"),
    "family": ("A close relative has rheumatoid arthritis", "أحد الأقارب المقربين مصاب بالتهاب المفاصل الروماتويدي"),
    "erosions": ("A radiology report mentions bone erosions", "تقرير الأشعة يذكر تآكلات في العظام"),
    "synovitis": ("A radiology report mentions joint lining inflammation (synovitis)",
                  "تقرير الأشعة يذكر التهاب الغشاء المبطن للمفصل"),
    "serology_neg": ("RF and anti-CCP are both negative (some people with RA still test negative)",
                     "تحليلا RF وAnti-CCP سلبيان (بعض مرضى الروماتويد تكون تحاليلهم سلبية رغم ذلك)"),
    "inflammation_normal": ("CRP and ESR are both normal", "تحليلا CRP وESR طبيعيان"),
    "large_only": ("Only large joints are marked, not hands, wrists or feet",
                   "المفاصل المحددة كبيرة فقط، وليست في اليدين أو الرسغين أو القدمين"),
    "degenerative": ("A radiology report describes wear-and-tear changes", "تقرير الأشعة يصف تغيرات ناتجة عن التآكل مع العمر"),
    "no_erosions": ("A radiology report says there are no erosions", "تقرير الأشعة يذكر عدم وجود تآكلات"),
    "missing_rf": ("Rheumatoid factor (RF)", "عامل الروماتويد (RF)"),
    "missing_anti_ccp": ("Anti-CCP", "تحليل Anti-CCP"),
    "missing_crp": ("CRP", "تحليل CRP"),
    "missing_esr": ("ESR", "سرعة الترسيب (ESR)"),
    "missing_joint_map": ("Which joints are affected (use the joint map)", "المفاصل المتأثرة (استخدم خريطة المفاصل)"),
    "missing_duration": ("How long the symptoms have lasted", "مدة استمرار الأعراض"),
}


def _t(key: str, lang: str, **kw) -> str:
    en, ar = TEXT[key]
    return (en if lang == "en" else ar).format(**kw)


def _pos(r: LabResult | None) -> bool | None:
    return None if r is None or r.flag == "unknown" else r.flag == "high"


def _finding(facts: Facts, name: str, status: str) -> bool:
    return any(f.get("finding") == name and f.get("status") == status for f in facts.findings)


def _involved(marks: dict[str, list[str]]) -> list[str]:
    return [site for site, kinds in marks.items() if kinds and joint_size(site)]


def summary(facts: Facts, lang: str = "en") -> dict[str, list[str]]:
    """{"toward": [...], "against": [...], "missing": [...]} in the patient's language."""
    toward, against, missing = [], [], []
    ccp, rf = facts.labs.get("anti_ccp"), facts.labs.get("rf")
    crp, esr = facts.labs.get("crp"), facts.labs.get("esr")
    if _pos(ccp):
        toward.append(_t("anti_ccp_pos", lang))
    if _pos(rf):
        toward.append(_t("rf_pos", lang))
    if _pos(crp) or _pos(esr):
        toward.append(_t("inflammation_raised", lang))

    involved = _involved(facts.marks)
    small = [s for s in involved if joint_size(s) == "small"]
    if small:
        toward.append(_t("small_joints", lang, n=len(small)))
    pairs = {s.replace("_left", "").replace("_right", "") for s in involved if "_left" in s} & \
            {s.replace("_left", "").replace("_right", "") for s in involved if "_right" in s}
    if pairs or "symmetric_joints" in facts.cues:
        toward.append(_t("both_sides", lang))
    if "duration_6_weeks" in facts.cues:
        toward.append(_t("duration", lang))
    if "morning_stiffness_30min" in facts.cues:
        toward.append(_t("stiffness", lang))
    if "family_history_ra" in facts.cues:
        toward.append(_t("family", lang))
    if _finding(facts, "erosions", "present"):
        toward.append(_t("erosions", lang))
    if _finding(facts, "synovitis", "present") or _finding(facts, "tenosynovitis", "present"):
        toward.append(_t("synovitis", lang))

    if _pos(ccp) is False and _pos(rf) is False:
        against.append(_t("serology_neg", lang))
    if _pos(crp) is False and _pos(esr) is False:
        against.append(_t("inflammation_normal", lang))
    if involved and not small:
        against.append(_t("large_only", lang))
    if _finding(facts, "degenerative_changes", "present"):
        against.append(_t("degenerative", lang))
    if _finding(facts, "erosions", "absent") and not _finding(facts, "erosions", "present"):
        against.append(_t("no_erosions", lang))

    for code in ("rf", "anti_ccp", "crp", "esr"):
        if code not in facts.labs:
            missing.append(_t(f"missing_{code}", lang))
    if not involved:
        missing.append(_t("missing_joint_map", lang))
    if "duration_6_weeks" not in facts.cues:
        missing.append(_t("missing_duration", lang))
    return {"toward": toward, "against": against, "missing": missing}


def context_block(facts: Facts) -> str:
    """English text for the RA chat's prompt: confirmed values and the evidence lists, so answers can use them."""
    lines = []
    for code, r in sorted(facts.labs.items()):
        lines.append(f"- {lab_mod.label(code, r.test_name, 'en')}: {r.value_text} {r.unit} "
                     f"(range {r.reference_range or 'not shown'}, {r.flag}, {r.taken_on or 'date not shown'})")
    s = summary(facts, "en")
    out = ["CONFIRMED LAB VALUES (latest of each):", *(lines or ["- none"])]
    if lines:
        out.append("(When a value has no unit or no range, do not call it high or low; say what is missing.)")
    checks = lab_mod.consistency_notes(list(facts.labs.values()))
    if checks:
        out.append("VALUES TO CHECK (tell the patient first, do not interpret these values until checked):")
        out += [f"- {c}" for c in checks]
    if facts.unconfirmed_lab_documents:
        out.append(f"({facts.unconfirmed_lab_documents} uploaded lab report(s) not yet confirmed by the patient; "
                   "their values are not used.)")
    if facts.findings:
        out.append("RADIOLOGY REPORT FINDINGS:")
        out += [f"- {f['finding']} {f['status']} {f.get('location', '')} ({f['date']})" for f in facts.findings]
    out += ["EVIDENCE TOWARD RA: " + ("; ".join(s["toward"]) or "none"),
            "EVIDENCE AGAINST RA: " + ("; ".join(s["against"]) or "none"),
            "MISSING INFORMATION: " + ("; ".join(s["missing"]) or "none"),
            "Use these lists to explain; never state or estimate whether the patient has RA."]
    return "\n".join(out)


# ---------------- ACR/EULAR 2010 (doctor report only) ----------------
# Wording of the score table in the report language. Test names (RF, anti-CCP/ACPA, CRP, ESR) and "ACR/EULAR 2010"
# stay in English in both languages: that is how they appear on lab reports and how patients and doctors say them.
ACR_TEXT = {
    "joints": ("Joint involvement", "إصابة المفاصل"),
    "serology": ("Serology (RF, ACPA)", "التحاليل المناعية (RF, ACPA)"),
    "acute": ("Acute-phase reactants (CRP, ESR)", "مؤشرات الالتهاب الحاد (CRP, ESR)"),
    "duration": ("Symptom duration", "مدة الأعراض"),
    "joints_none": ("no joints marked", "لم يتم تحديد أي مفاصل"),
    "joints_basis": ("{small} small, {large} large joints tender or swollen (patient-marked joint map, not a "
                     "clinician examination)",
                     "{small} من المفاصل الصغيرة و{large} من المفاصل الكبيرة مؤلمة أو متورمة (حددها المريض على خريطة "
                     "المفاصل، وليست فحصًا من الطبيب)"),
    "sero_none": ("RF and anti-CCP not available", "تحليلا RF وanti-CCP غير متوفرين"),
    "sero_negative": ("{test} {value} negative", "{test} {value} سلبي"),
    "sero_level": ("{test} {value} {op} 3× ULN ({uln}{assumed})",
                   "{test} {value} {op} 3 أضعاف الحد الأعلى الطبيعي ({uln}{assumed})"),
    "sero_assumed": (", standard cut-off assumed", "، بافتراض الحد القياسي"),
    "sero_no_titre": ("{test} {value} (no titre, scored low-positive)",
                      "{test} {value} (بدون قيمة رقمية، احتُسب إيجابيًا منخفضًا)"),
    "acute_none": ("CRP and ESR not available", "تحليلا CRP وESR غير متوفرين"),
    "flag_high": ("high", "مرتفع"),
    "flag_normal": ("normal", "طبيعي"),
    "flag_low": ("low", "منخفض"),
    "duration_yes": ("≥ 6 weeks (reported by patient)", "6 أسابيع أو أكثر (حسب ما ذكره المريض)"),
    "duration_none": ("not stated", "غير مذكورة"),
    "heading": ("## ACR/EULAR 2010 classification score (for the clinician)",
                "## درجة تصنيف ACR/EULAR 2010 (للطبيب)"),
    "columns": ("| Domain | Points | Basis |", "| المجال | النقاط | الأساس |"),
    "total": ("Total", "المجموع"),
    "total_complete": ("**{score} / 10** (6 or more meets the classification threshold)",
                       "**{score} / 10** (6 أو أكثر يحقق حد التصنيف)"),
    "total_partial": ("**{score} / 10 from the available data**; at most {max} once the missing domains are known",
                      "**{score} / 10 من البيانات المتوفرة**؛ وبحد أقصى {max} عند معرفة المجالات الناقصة"),
    "note_aid": ("Computed by MedAssist from patient-confirmed lab values, patient-reported symptoms and a self-marked "
                 "joint map. It is a classification aid for the clinician, not a diagnosis.",
                 "حسبها MedAssist من قيم تحاليل أكّدها المريض، وأعراض ذكرها المريض، وخريطة مفاصل حددها بنفسه. "
                 "هي أداة مساعدة للتصنيف للطبيب، وليست تشخيصًا."),
    "note_synovitis": ("The criteria apply only to patients with at least one joint with clinical synovitis on "
                       "examination, not better explained by another disease.",
                       "تنطبق المعايير فقط على المرضى الذين لديهم مفصل واحد على الأقل به التهاب في الغشاء الزلالي عند "
                       "الفحص السريري، ولا يفسره مرض آخر بشكل أفضل."),
    "note_no_swollen": ("The patient has not marked any joint as swollen.", "لم يحدد المريض أي مفصل على أنه متورم."),
}
MAX_POINTS = {"joints": 5, "serology": 3, "acute": 1, "duration": 1}


def _a(key: str, lang: str, **kw) -> str:
    en, ar = ACR_TEXT[key]
    return (ar if lang == "ar" else en).format(**kw)


@dataclass
class Domain:
    key: str                # joints | serology | acute | duration (fixed, whatever the language)
    name: str
    points: int | None      # None = not enough information
    basis: str


def _serology(rf: LabResult | None, ccp: LabResult | None, lang: str = "en") -> Domain:
    name = _a("serology", lang)
    measured = [r for r in (rf, ccp) if r is not None and r.flag != "unknown"]
    if not measured:
        return Domain("serology", name, None, _a("sero_none", lang))
    best, basis = 0, []
    for r in measured:
        uln, from_report = lab_mod.upper_limit(r.test_code, r.reference_range)
        if r.flag != "high":
            basis.append(_a("sero_negative", lang, test=r.test_name, value=r.value_text))
            continue
        if r.value_num is not None and uln:
            level = 3 if r.value_num > 3 * uln else 2
            basis.append(_a("sero_level", lang, test=r.test_name, value=r.value_text, op=">" if level == 3 else "≤",
                            uln=f"{uln:g}", assumed="" if from_report else _a("sero_assumed", lang)))
        else:  # positive without a number: scored as low-positive, as the criteria direct
            level = 2
            basis.append(_a("sero_no_titre", lang, test=r.test_name, value=r.value_text))
        best = max(best, level)
    return Domain("serology", name, best, "; ".join(basis))


def _flag(flag: str, lang: str) -> str:
    return _a(f"flag_{flag}", lang) if f"flag_{flag}" in ACR_TEXT else flag


def acr_eular(facts: Facts, lang: str = "en") -> dict:
    """The score by fixed rules. `lang` ("en"/"ar") changes only the wording of names and bases, never the points."""
    involved = _involved(facts.marks)
    small = [s for s in involved if joint_size(s) == "small"]
    large = [s for s in involved if joint_size(s) == "large"]
    if not involved:
        joints = Domain("joints", _a("joints", lang), None, _a("joints_none", lang))
    else:
        total = len(involved)
        pts = 5 if total > 10 and small else 3 if len(small) >= 4 else 2 if small else 1 if len(large) >= 2 else 0
        joints = Domain("joints", _a("joints", lang), pts, _a("joints_basis", lang, small=len(small), large=len(large)))

    crp, esr = facts.labs.get("crp"), facts.labs.get("esr")
    measured = [r for r in (crp, esr) if r is not None and r.flag != "unknown"]
    if not measured:
        acute = Domain("acute", _a("acute", lang), None, _a("acute_none", lang))
    else:
        abnormal = [r for r in measured if r.flag == "high"]
        acute = Domain("acute", _a("acute", lang), 1 if abnormal else 0,
                       "; ".join(f"{r.test_name} {r.value_text} {r.unit} ({_flag(r.flag, lang)})" for r in measured))

    if "duration_6_weeks" in facts.cues:
        duration = Domain("duration", _a("duration", lang), 1, _a("duration_yes", lang))
    else:
        duration = Domain("duration", _a("duration", lang), None, _a("duration_none", lang))

    domains = [joints, _serology(facts.labs.get("rf"), facts.labs.get("anti_ccp"), lang), acute, duration]
    known = sum(d.points or 0 for d in domains)
    unknown_max = sum(MAX_POINTS[d.key] for d in domains if d.points is None)
    return {"domains": domains, "score": known, "max_possible": known + unknown_max, "lang": lang,
            "complete": unknown_max == 0, "swollen_joint_marked": any("swollen" in facts.marks.get(s, []) for s in involved)}


def acr_eular_markdown(result: dict) -> str:
    lang = result.get("lang", "en")
    rows = "\n".join(f"| {d.name} | {'—' if d.points is None else d.points} | {d.basis} |" for d in result["domains"])
    if result["complete"]:
        total = _a("total_complete", lang, score=result["score"])
    else:
        total = _a("total_partial", lang, score=result["score"], max=result["max_possible"])
    notes = [_a("note_aid", lang), _a("note_synovitis", lang)]
    if not result["swollen_joint_marked"]:
        notes.append(_a("note_no_swollen", lang))
    return (_a("heading", lang) + "\n\n" + _a("columns", lang) + "\n|---|---|---|\n" + rows
            + f"\n\n{_a('total', lang)}: {total}\n\n" + "\n".join(f"- {n}" for n in notes) + "\n")
