"""Phase 3: document type detection, lab values, confirmation, evidence summary and ACR/EULAR score (offline)."""
import io
import json
import uuid
from datetime import date

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from medassist import evidence, labs, llm
from medassist.auth import register_patient
from medassist.db import repository as repo
from medassist.db.models import ChatType, Document, DocumentKind, JointMapEntry, LabResult
from medassist.db.session import init_db, session_scope
from medassist.documents import processing


def _model(monkeypatch, *replies):
    model = FakeListChatModel(responses=list(replies))
    monkeypatch.setattr(llm, "get_chat_model", lambda **k: model)


@pytest.fixture
def patient_id():
    init_db()
    with session_scope() as db:
        return register_patient(db, f"d{uuid.uuid4().hex[:10]}@x.test", "pw-123456", "D").id


# ---------- test names, numbers and flags ----------
@pytest.mark.parametrize("name,code", [
    ("C-Reactive Protein (CRP)", "crp"), ("hs-CRP", "crp"), ("Anti CCP Ab", "anti_ccp"), ("ACPA", "anti_ccp"),
    ("Rheumatoid Factor", "rf"), ("RF (latex)", "rf"), ("ESR 1st hour", "esr"), ("S.G.P.T (ALT)", "alt"),
    ("Hb", "hemoglobin"), ("سرعة الترسيب", "esr"), ("Serum Creatinine", "creatinine"),
    ("HbA1c", None), ("Salt intake", None), ("Vitamin D", None),
])
def test_match_test(name, code):
    assert labs.match_test(name) == code


def test_numbers_ranges_and_flags():
    assert labs.parse_number("<0.5") == 0.5 and labs.parse_number("١٢٫٥") == 12.5
    assert labs.parse_number("Negative") is None
    assert labs.parse_range("0 - 5") == (0, 5) and labs.parse_range("< 20") == (None, 20)
    assert labs.parse_range("3.5–5.0") == (3.5, 5.0) and labs.parse_range("") == (None, None)
    assert labs.compute_flag("12", 12, "0-5") == "high"
    assert labs.compute_flag("3", 3, "<5") == "normal"
    assert labs.compute_flag("Positive", None, "") == "high"
    assert labs.compute_flag("Negative", None, "") == "normal"
    assert labs.compute_flag("8", 8, "", model_flag="HIGH") == "high"
    assert labs.upper_limit("anti_ccp", "< 17") == (17, True)
    assert labs.upper_limit("anti_ccp", "") == (20, False)


# ---------- processing ----------
LAB_TEXT = "Rheumatology panel\nCRP 18 mg/L (0-5)\nRF 9 IU/mL (<14)\nAnti-CCP 85 U/mL (<20)\nDate 02/10/2026"


def test_lab_report_is_detected_and_values_wait_for_confirmation(monkeypatch):
    _model(monkeypatch, '{"type": "lab_report", "description": "RA blood tests"}', json.dumps([
        {"fact": "CRP", "value": "18", "unit": "mg/L", "reference_range": "0-5", "flag": "high", "date": "2026-10-02"},
        {"fact": "Anti-CCP", "value": "85", "unit": "U/mL", "reference_range": "<20", "flag": "unknown", "date": ""},
    ]))
    doc = Document(kind=DocumentKind.medical_document, filename="labs.txt", content_type="text/plain", storage_uri="x")
    processing.process(doc, LAB_TEXT.encode())
    assert doc.kind == DocumentKind.lab_report
    data = doc.extracted_data
    assert data["labs_confirmed"] is False and data["ra_use"] == "labs"
    assert [r["test_code"] for r in data["labs"]] == ["crp", "anti_ccp"]
    assert data["labs"][1]["flag"] == "high"          # computed from the range, not the model's "unknown"
    assert data["labs"][0]["taken_on"] == "2026-10-02"
    json.dumps(data)                                  # stored as JSON: no date objects left


def test_radiology_report_findings(monkeypatch):
    _model(monkeypatch, '{"type": "radiology_report", "description": "hand x-ray"}', json.dumps({
        "modality": "x-ray", "body_part": "both hands",
        "findings": [{"finding": "erosions", "status": "present", "location": "right MCP 2", "quote": "erosion"},
                     {"finding": "joint_space_narrowing", "status": "ABSENT", "location": "", "quote": "preserved"}],
        "summary_en": "Small erosion at one knuckle.", "summary_ar": "تآكل صغير في مفصل واحد."}))
    doc = Document(kind=DocumentKind.medical_document, filename="xr.txt", content_type="text/plain", storage_uri="x")
    processing.process(doc, b"X-ray both hands. Impression: marginal erosion at right 2nd MCP. Joint spaces preserved.")
    assert doc.kind == DocumentKind.radiology_report
    findings = doc.extracted_data["radiology"]["findings"]
    assert findings[0]["status"] == "present" and findings[1]["status"] == "absent"


def test_picture_without_text_is_a_scan_and_is_never_read(monkeypatch):
    def boom(**k):
        raise AssertionError("no model call for a scan picture")

    monkeypatch.setattr(llm, "get_chat_model", boom)
    monkeypatch.setattr(processing, "ocr_image", lambda data: "  L  ")
    doc = Document(kind=DocumentKind.medical_document, filename="hand.png", content_type="image/png", storage_uri="x")
    processing.process(doc, b"\x89PNG")
    assert doc.kind == DocumentKind.scan_image and doc.extracted_data["ra_use"] == "image_not_read"


def test_detection_falls_back_to_keywords_when_the_model_fails(monkeypatch):
    def broken(**k):
        raise RuntimeError("down")

    monkeypatch.setattr(llm, "get_chat_model", broken)
    assert processing.classify("CRP 12 mg/L reference range 0-5, ALT 30 U/L")[0] == "lab_report"
    assert processing.classify("MRI of the right wrist. Impression: synovitis.")[0] == "radiology_report"
    assert processing.classify("Prescription: paracetamol")[0] == "other_medical"


def test_dicom_personal_tags_are_removed_before_storage():
    pydicom = pytest.importorskip("pydicom")
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = generate_uid()
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset("x.dcm", {}, file_meta=meta, preamble=b"\0" * 128)
    ds.PatientName, ds.PatientID, ds.PatientBirthDate = "Ali^Mona", "12345", "19800101"
    ds.InstitutionName, ds.Modality, ds.BodyPartExamined = "Cairo Hospital", "CR", "HAND"
    buf = io.BytesIO()
    ds.save_as(buf, enforce_file_format=True)

    cleaned, info = processing.prepare_upload(buf.getvalue(), "hand.dcm", "application/octet-stream")
    out = pydicom.dcmread(io.BytesIO(cleaned))
    assert "PatientName" not in out and "PatientID" not in out and "InstitutionName" not in out
    assert out.Modality == "CR" and info["personal_tags_removed"] == 4
    assert b"Ali^Mona" not in cleaned and b"Cairo Hospital" not in cleaned
    doc = Document(kind=DocumentKind.medical_document, filename="hand.dcm", content_type="application/dicom",
                   storage_uri="x")
    processing.process(doc, cleaned, dicom_info=info)
    assert doc.kind == DocumentKind.scan_image and doc.extracted_data["dicom"]["body_part"] == "HAND"


def test_non_dicom_upload_is_unchanged():
    assert processing.prepare_upload(b"%PDF", "a.pdf", "application/pdf") == (b"%PDF", None)


# ---------- confirmation and time series ----------
def test_confirmed_values_become_the_time_series(patient_id):
    from medassist.ui import confirm_lab_document

    with session_scope() as db:
        doc = Document(patient_id=patient_id, kind=DocumentKind.lab_report, filename="l.pdf",
                       content_type="application/pdf", storage_uri="x",
                       extracted_data={"labs": [{"test_name": "CRP", "value_text": "18"}], "labs_confirmed": False})
        db.add(doc)
        db.flush()
        doc_id = doc.id
    edited = [{"test_name": "CRP", "value_text": "1.8", "unit": "mg/L", "reference_range": "0-5", "taken_on": ""},
              {"test_name": "Anti-CCP", "value_text": "85", "unit": "U/mL", "reference_range": "<20",
               "taken_on": "2026-10-02"},
              {"test_name": "", "value_text": ""}]                       # empty row added in the editor
    assert confirm_lab_document(doc_id, patient_id, edited) == 2
    assert confirm_lab_document(doc_id, patient_id, edited) == 2        # confirming again replaces, not duplicates
    with session_scope() as db:
        series = labs.history(db, patient_id)
        assert [(r.test_code, r.flag) for r in series] == [("anti_ccp", "high"), ("crp", "normal")]
        assert db.get(Document, doc_id).extracted_data["labs_confirmed"] is True
    with pytest.raises(PermissionError):
        confirm_lab_document(doc_id, patient_id + 999, edited)


# ---------- evidence summary ----------
def _lab(code, value, rng, flag=None, name=None):
    num = labs.parse_number(value)
    return LabResult(test_code=code, test_name=name or code, value_text=value, value_num=num, unit="",
                     reference_range=rng, flag=flag or labs.compute_flag(value, num, rng, code), taken_on=date(2026, 10, 2))


def test_evidence_lists_toward_against_and_missing():
    facts = evidence.Facts(
        labs={"anti_ccp": _lab("anti_ccp", "85", "<20"), "crp": _lab("crp", "18", "0-5")},
        cues={"duration_6_weeks", "morning_stiffness_30min"},
        marks={"hand_left_mcp_2": ["swollen"], "hand_right_mcp_2": ["tender", "swollen"]},
    )
    s = evidence.summary(facts, "en")
    assert any("Anti-CCP" in x for x in s["toward"]) and any("2 small joints" in x for x in s["toward"])
    assert any("both sides" in x for x in s["toward"])
    assert s["against"] == []
    assert s["missing"] == ["Rheumatoid factor (RF)", "ESR"]
    assert evidence.summary(facts, "ar")["toward"][0] == "تحليل Anti-CCP إيجابي"


def test_evidence_against_and_no_verdict():
    facts = evidence.Facts(
        labs={k: _lab(k, "Negative" if k in ("rf", "anti_ccp") else "2", "0-10") for k in ("rf", "anti_ccp", "crp", "esr")},
        marks={"knee_left": ["tender"]},
        findings=[{"finding": "degenerative_changes", "status": "present", "date": "2026-10-01"}],
    )
    s = evidence.summary(facts, "en")
    assert len(s["against"]) == 4 and s["toward"] == []
    assert "never state" in evidence.context_block(facts)


# ---------- ACR/EULAR 2010 ----------
def test_acr_eular_full_score():
    facts = evidence.Facts(
        labs={"rf": _lab("rf", "100", "<14"), "anti_ccp": _lab("anti_ccp", "30", "<20"), "crp": _lab("crp", "18", "0-5")},
        cues={"duration_6_weeks"},
        marks={f"hand_{side}_mcp_{d}": ["swollen"] for side in ("left", "right") for d in (2, 3)} | {"knee_left": ["tender"]},
    )
    r = evidence.acr_eular(facts)
    assert [d.points for d in r["domains"]] == [3, 3, 1, 1]   # 4 small joints; RF > 3x ULN; CRP high; >= 6 weeks
    assert r["score"] == 8 and r["complete"] and r["swollen_joint_marked"]
    md = evidence.acr_eular_markdown(r)
    assert "**8 / 10**" in md and "not a diagnosis" in md

    ar = evidence.acr_eular(facts, "ar")  # same points; Arabic wording; test names stay in English
    assert [d.points for d in ar["domains"]] == [3, 3, 1, 1] and ar["score"] == 8
    md_ar = evidence.acr_eular_markdown(ar)
    assert "ACR/EULAR 2010" in md_ar and "المجموع" in md_ar and "ليست تشخيصًا" in md_ar
    assert all(name in md_ar for name in ("RF", "ACPA", "CRP", "ESR")) and "Joint involvement" not in md_ar
    assert "مرتفع" in md_ar and "(high)" not in md_ar


@pytest.mark.parametrize("marks,points", [
    ({"knee_left": ["tender"]}, 0),
    ({"knee_left": ["tender"], "knee_right": ["tender"]}, 1),
    ({"wrist_left": ["swollen"]}, 2),
    ({"foot_left_mtp_1": ["swollen"]}, None),                       # first MTP is excluded
    ({**{f"hand_left_pip_{d}": ["swollen"] for d in range(2, 6)},
      **{f"hand_right_pip_{d}": ["swollen"] for d in range(2, 6)},
      "knee_left": ["tender"], "knee_right": ["tender"], "elbow_left": ["tender"]}, 5),   # 11 joints
])
def test_acr_eular_joint_points(marks, points):
    assert evidence.acr_eular(evidence.Facts(marks=marks))["domains"][0].points == points


def test_acr_eular_incomplete_and_positive_without_number():
    r = evidence.acr_eular(evidence.Facts(labs={"rf": _lab("rf", "Positive", "")}))
    assert r["domains"][1].points == 2 and not r["complete"]
    assert r["score"] == 2 and r["max_possible"] == 9
    assert "at most 9" in evidence.acr_eular_markdown(r)


# ---------- gathering from the database ----------
def test_gather_uses_confirmed_values_cues_latest_map_and_report_findings(patient_id):
    with session_scope() as db:
        labs.save_confirmed(db, patient_id, None, [{"test_name": "CRP", "value_text": "18", "reference_range": "0-5"}])
        conv = repo.create_conversation(db, patient_id, ChatType.general)
        repo.add_message(db, conv.id, "assistant", "x", flags={"ra_cues": ["duration_6_weeks"]})
        db.add(JointMapEntry(patient_id=patient_id, marks={"knee_left": ["tender"]}))
        db.flush()
        db.add(JointMapEntry(patient_id=patient_id, marks={"wrist_left": ["swollen"]}))
        db.add(Document(patient_id=patient_id, kind=DocumentKind.lab_report, filename="u.pdf", content_type="x",
                        storage_uri="x", extracted_data={"labs": [{"test_name": "RF"}], "labs_confirmed": False}))
        db.add(Document(patient_id=patient_id, kind=DocumentKind.radiology_report, filename="r.pdf", content_type="x",
                        storage_uri="x", extracted_data={"radiology": {"findings": [
                            {"finding": "erosions", "status": "present"}]}}))
    with session_scope() as db:
        facts = evidence.gather(db, patient_id)
    assert set(facts.labs) == {"crp"} and facts.cues == {"duration_6_weeks"}
    assert facts.marks == {"wrist_left": ["swollen"]}
    assert facts.unconfirmed_lab_documents == 1 and facts.findings[0]["finding"] == "erosions"
    assert "not yet confirmed" in evidence.context_block(facts)


def test_doctor_report_appends_the_computed_score(monkeypatch, patient_id):
    from medassist.reports import doctor_prep

    monkeypatch.setattr(doctor_prep, "get_chat_model",
                        lambda **k: FakeListChatModel(responses=["## Patient summary\nText from the model."]))
    with session_scope() as db:
        labs.save_confirmed(db, patient_id, None, [{"test_name": "Anti-CCP", "value_text": "85",
                                                    "reference_range": "<20"}])
    report = doctor_prep.generate_report(patient_id)
    assert report.content_markdown.startswith("## Patient summary")
    assert "ACR/EULAR 2010 classification score" in report.content_markdown
    assert "| Serology (RF, ACPA) | 3 |" in report.content_markdown


def test_creatinine_that_does_not_fit_egfr_is_flagged_for_checking():
    from medassist import evidence as ev
    from medassist.labs import consistency_notes

    bad = [{"test_name": "Creatinine", "value_text": "11.51", "unit": ""},
           {"test_name": "eGFR", "value_text": "134.19", "unit": "ml/min/1.73m2"}]
    assert consistency_notes(bad)
    assert not consistency_notes([{**bad[0], "value_text": "0.65", "unit": "mg/dL"}, bad[1]])
    assert not consistency_notes([{**bad[0], "value_text": "58", "unit": "umol/L"}, bad[1]])
    assert not consistency_notes(bad[:1])  # nothing to compare with

    class R:  # LabResult-like
        def __init__(self, code, name, value, unit):
            self.test_code, self.test_name, self.value_text, self.unit = code, name, value, unit
            self.reference_range, self.flag, self.taken_on = "", "unknown", None
    facts = ev.Facts(labs={"creatinine": R("creatinine", "Creatinine", "11.51", ""),
                           "egfr": R("egfr", "eGFR", "134.19", "")})
    block = ev.context_block(facts)
    assert "VALUES TO CHECK" in block and "do not fit together" in block


def test_ratio_and_category_rows_are_not_filed_as_the_test_they_mention():
    # From a real kidney panel: the ratio's 11.51 was being stored as creatinine, and "G1" as the eGFR.
    from medassist.labs import match_test

    assert match_test("SERUM CREATININE") == "creatinine"
    assert match_test("EGFR") == "egfr"
    for name in ("BUN / CREATININE RATIO", "UREA / CREATININE RATIO", "EGFR CATEGORY",
                 "Creatinine clearance", "Urine creatinine"):
        assert match_test(name) is None, name
