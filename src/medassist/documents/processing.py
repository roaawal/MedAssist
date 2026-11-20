"""Document pipeline for the RA chat (docs/PLAN.md section 5).

1. DICOM files have personal tags removed before they are stored (`prepare_upload`).
2. Text is read: Azure AI Document Intelligence when configured (scans, photos, tables, Arabic); otherwise pypdf for
   digital PDFs and Tesseract for images.
3. The type is detected: lab report, written radiology report, scan image (a picture with no report text), or other.
4. Lab report → values extracted and normalised; they wait for the patient to confirm them before they count.
   Radiology report → findings extracted (erosions, synovitis, joint-space narrowing...) with a plain explanation.
   Scan image → stored and shown only. The app never reads the image itself.
   Anything else → stored and readable, marked "not used for RA".
"""
from __future__ import annotations

import io
import json
import logging
import re

from langchain_core.messages import HumanMessage, SystemMessage

from medassist.db.models import Document, DocumentKind, ProcessingStatus
from medassist.memory import parse_json_array

log = logging.getLogger(__name__)

IMAGING_KINDS = {DocumentKind.xray, DocumentKind.mri, DocumentKind.ultrasound, DocumentKind.scan_image}
DICOM_TYPES = {"application/dicom", "application/dicom+json"}
MIN_REPORT_CHARS = 60  # an image with less readable text than this is treated as a scan picture, not a report

LAB_EXTRACT_PROMPT = """\
Extract laboratory results from this report text. Return ONLY a JSON array of objects:
[{"fact": "<test name>", "value": "<value>", "unit": "<unit>", "reference_range": "<range or empty>",
  "flag": "high|low|normal|unknown", "date": "<YYYY-MM-DD or empty>"}]
Use the test name as written (English if available). Keep the value exactly as written, including "<", ">",
"positive" or "negative". Return [] if no lab values are present.
"""

CLASSIFY_PROMPT = """\
Classify this medical document. Return ONLY JSON: {"type": "lab_report" | "radiology_report" | "other_medical",
"description": "<what it is, max 8 words, English>"}
- lab_report: blood, urine or other laboratory test results with values.
- radiology_report: the written report of an X-ray, MRI, CT, ultrasound or DEXA scan.
- other_medical: anything else (ECG, endoscopy, prescription, discharge letter, sick note...).
"""

RADIOLOGY_PROMPT = """\
Read this written radiology report. Return ONLY JSON:
{"modality": "x-ray|mri|ultrasound|ct|other", "body_part": "<English>", "date": "<YYYY-MM-DD or empty>",
 "findings": [{"finding": "<one label below>", "status": "present|absent", "location": "<joints, English>",
               "quote": "<the report's exact words>"}],
 "summary_en": "<2-3 plain sentences for a patient, no diagnosis>",
 "summary_ar": "<the same in simple Modern Standard Arabic>"}
Finding labels: erosions, synovitis, joint_space_narrowing, effusion, periarticular_osteopenia, tenosynovitis,
bone_marrow_oedema, degenerative_changes, other.
Use "absent" only when the report explicitly says the finding is not there (for example "no erosions").
Do not add anything the report does not say.
"""

# DICOM tags that identify a person. Removed before the file is stored.
DICOM_PERSONAL_TAGS = (
    "PatientName", "PatientID", "PatientBirthDate", "PatientBirthTime", "PatientAddress", "PatientTelephoneNumbers",
    "OtherPatientIDs", "OtherPatientNames", "OtherPatientIDsSequence", "PatientMotherBirthName", "MilitaryRank",
    "EthnicGroup", "PatientReligiousPreference", "MedicalRecordLocator", "ReferringPhysicianName",
    "ReferringPhysicianAddress", "ReferringPhysicianTelephoneNumbers", "PerformingPhysicianName",
    "NameOfPhysiciansReadingStudy", "OperatorsName", "PhysiciansOfRecord", "RequestingPhysician", "InstitutionName",
    "InstitutionAddress", "InstitutionalDepartmentName", "StationName", "AccessionNumber", "StudyID",
    "IssuerOfPatientID", "ResponsiblePerson", "ResponsibleOrganization",
)


def is_dicom(filename: str, content_type: str) -> bool:
    return content_type in DICOM_TYPES or filename.lower().endswith(".dcm")


def prepare_upload(data: bytes, filename: str, content_type: str) -> tuple[bytes, dict | None]:
    """(bytes to store, DICOM details or None). DICOM: personal and private tags removed; the image is kept."""
    if not is_dicom(filename, content_type):
        return data, None
    try:
        import pydicom
    except ImportError as exc:  # never store a DICOM file that still carries personal details
        raise RuntimeError("DICOM upload needs the pydicom package (pip install pydicom).") from exc
    ds = pydicom.dcmread(io.BytesIO(data), force=True)
    removed = 0
    for tag in DICOM_PERSONAL_TAGS:
        if tag in ds:
            delattr(ds, tag)
            removed += 1
    ds.remove_private_tags()
    ds.PatientIdentityRemoved = "YES"
    out = io.BytesIO()
    ds.save_as(out)
    info = {"modality": str(ds.get("Modality", "")), "body_part": str(ds.get("BodyPartExamined", "")),
            "study_date": str(ds.get("StudyDate", "")), "personal_tags_removed": removed}
    return out.getvalue(), info


def extract_text(data: bytes, content_type: str, meta: dict | None = None, fields: list | None = None) -> str:
    """Best available text.

    `meta`   ← engine/page/table counts (safe for telemetry).
    `fields` ← key-value pairs when DOCINTEL_KEY_VALUE_PAIRS=true. These can contain patient details, so they are
               kept apart from `meta` and stored only in the patient's document record, never in telemetry.
    """
    from medassist.config import get_settings
    from medassist.documents import docintel

    meta = meta if meta is not None else {}
    if docintel.is_enabled() and docintel.supports(content_type):
        try:
            want_pairs = get_settings().docintel_key_value_pairs
            res = docintel.analyze(data, key_value_pairs=want_pairs)
            meta.update(engine="azure_document_intelligence", pages=res.pages, tables=res.tables,
                        languages=res.languages, key_value_pairs=want_pairs, fields_found=len(res.key_value_pairs))
            if fields is not None:
                fields.extend(res.key_value_pairs)
            return res.markdown
        except Exception as exc:  # fall back to local extraction rather than losing the upload
            log.warning("Document Intelligence failed, using local extraction: %s", exc)
            meta["docintel_error"] = type(exc).__name__
    meta.setdefault("engine", "local")
    return _extract_text_local(data, content_type)


def _extract_text_local(data: bytes, content_type: str) -> str:
    if content_type == "application/pdf":
        from pypdf import PdfReader

        text = "\n".join((p.extract_text() or "") for p in PdfReader(io.BytesIO(data)).pages)
        if len(text.strip()) > 50:
            return text
        log.info("PDF has no text layer – needs OCR (stage 2)")
        return ""
    if content_type.startswith("text/"):
        return data.decode("utf-8", errors="replace")
    if content_type.startswith("image/"):
        return ocr_image(data)
    return ""


def ocr_image(data: bytes) -> str:
    """OCR. Returns '' when Tesseract is not installed."""
    try:
        import pytesseract
        from PIL import Image

        return pytesseract.image_to_string(Image.open(io.BytesIO(data)), lang="eng+ara")
    except Exception as exc:
        log.info("OCR unavailable: %s", exc)
        return ""


def extract_lab_values(text: str, fields: list[dict] | None = None) -> list[dict]:
    from medassist.llm import get_chat_model

    if fields:  # header fields (e.g. "Collection date") help the model date each result
        header = "\n".join(f"{f['key']}: {f['value']}" for f in fields[:40])
        text = f"REPORT HEADER FIELDS:\n{header}\n\nREPORT:\n{text}"
    out = get_chat_model(temperature=0).invoke([SystemMessage(LAB_EXTRACT_PROMPT), HumanMessage(text[:12000])])
    return [
        {"test": r.pop("fact"), **r} for r in parse_json_array(str(out.content))
    ]


def _json_object(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return {}
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}


_LAB_WORDS = re.compile(r"reference range|normal range|ref\.? range|u/l|mg/dl|mg/l|g/dl|iu/ml|mm/h|"
                        r"المعدل الطبيعي|النتيجة", re.I)
_RADIOLOGY_WORDS = re.compile(r"\b(radiograph|x-ray|xray|mri|ultrasound|sonograph|impression)\b|أشعة|رنين|سونار", re.I)


def classify(text: str) -> tuple[str, str]:
    """("lab_report" | "radiology_report" | "other_medical", short description). Model first, keywords if it fails."""
    from medassist.llm import get_chat_model

    try:
        out = get_chat_model(temperature=0).invoke([SystemMessage(CLASSIFY_PROMPT), HumanMessage(text[:4000])])
        data = _json_object(str(out.content))
        if data.get("type") in ("lab_report", "radiology_report", "other_medical"):
            return data["type"], str(data.get("description") or "")
    except Exception as exc:
        log.warning("Document type detection failed, using keywords: %s", exc)
    if len(_LAB_WORDS.findall(text)) >= 2:
        return "lab_report", ""
    if _RADIOLOGY_WORDS.search(text):
        return "radiology_report", ""
    return "other_medical", ""


def extract_radiology(text: str) -> dict:
    from medassist.llm import get_chat_model

    out = get_chat_model(temperature=0).invoke([SystemMessage(RADIOLOGY_PROMPT), HumanMessage(text[:12000])])
    data = _json_object(str(out.content))
    findings = [f for f in data.get("findings") or [] if isinstance(f, dict) and f.get("finding")]
    for f in findings:
        f["status"] = "absent" if str(f.get("status")).lower() == "absent" else "present"
    data["findings"] = findings
    return data


KIND_FOR_TYPE = {"lab_report": DocumentKind.lab_report, "radiology_report": DocumentKind.radiology_report,
                 "other_medical": DocumentKind.medical_document}


def process(doc: Document, data: bytes, *, auto_detect: bool = True, dicom_info: dict | None = None) -> None:
    """Mutates `doc` in place: detected kind, extracted text and data, status.

    `auto_detect=False` keeps the kind the patient picked (a scan kind still becomes a report if it has text).
    """
    from medassist.labs import normalise_row

    doc.status = doc.status or ProcessingStatus.uploaded  # column default only applies on insert
    meta: dict = {}
    fields: list[dict] = []
    result: dict = {}
    try:
        if dicom_info is not None or is_dicom(doc.filename, doc.content_type):
            doc.kind = DocumentKind.scan_image
            result.update(detected="scan_image", dicom=dicom_info or {}, ra_use="image_not_read")
            return
        text = extract_text(data, doc.content_type, meta, fields)
        result["extraction"] = meta
        if fields:
            result["fields"] = fields
        if text:
            doc.extracted_text = text
            doc.status = ProcessingStatus.text_extracted

        if doc.content_type.startswith("image/") and len(text.strip()) < MIN_REPORT_CHARS:
            doc.kind = DocumentKind.scan_image  # a picture with (almost) no words: a scan, not a report
            result.update(detected="scan_image", ra_use="image_not_read")
            return
        if not text.strip():
            result["ra_use"] = "no_text"
            return

        if auto_detect or doc.kind in IMAGING_KINDS:
            detected, description = classify(text)
            doc.kind = KIND_FOR_TYPE[detected]
            result["description"] = description
        result["detected"] = doc.kind.value

        if doc.kind == DocumentKind.lab_report:
            labs = [normalise_row(r) for r in extract_lab_values(text, fields)]
            result["labs"] = [dict(r, taken_on=r["taken_on"].isoformat() if r["taken_on"] else "") for r in labs]
            result["labs_confirmed"] = False
            result["ra_use"] = "labs"
            if labs:
                doc.status = ProcessingStatus.analyzed
        elif doc.kind == DocumentKind.radiology_report:
            result["radiology"] = extract_radiology(text)
            result["ra_use"] = "findings"
            doc.status = ProcessingStatus.analyzed
        else:
            result["ra_use"] = "not_used"
    except Exception as exc:
        log.exception("Document processing failed")
        doc.status = ProcessingStatus.failed
        result["error"] = str(exc)
    finally:
        doc.extracted_data = result
        from medassist.observability import track

        track("document_processed", kind=doc.kind.value, content_type=doc.content_type,
              status=doc.status.value, engine=meta.get("engine", "none"), pages=meta.get("pages", 0))
