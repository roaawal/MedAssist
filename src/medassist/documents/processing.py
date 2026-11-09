"""Staged document pipeline.

Stage 1: store the file; extract text.
Stage 2: OCR + layout with Azure AI Document Intelligence when configured (scanned PDFs, photos, tables,
         Arabic); local fallback = pypdf for digital PDFs and Tesseract for images.
         LLM-based structured extraction of lab values runs on the extracted text.
Stage 3 (later): medical-image analysis (X-ray / MRI / ultrasound) with a validated model; until then images
         are stored and shown to doctors but NOT interpreted by AI.
"""
from __future__ import annotations

import io
import logging

from langchain_core.messages import HumanMessage, SystemMessage

from medassist.db.models import Document, DocumentKind, ProcessingStatus
from medassist.memory import parse_json_array

log = logging.getLogger(__name__)

IMAGING_KINDS = {DocumentKind.xray, DocumentKind.mri, DocumentKind.ultrasound}

LAB_EXTRACT_PROMPT = """\
Extract laboratory results from this report text. Return ONLY a JSON array of objects:
[{"fact": "<test name>", "value": "<value>", "unit": "<unit>", "reference_range": "<range or empty>",
  "flag": "high|low|normal|unknown", "date": "<YYYY-MM-DD or empty>"}]
Use the test name as written (English if available). Return [] if no lab values are present.
"""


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
    """Stage 2: OCR. Returns '' when Tesseract is not installed."""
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


def process(doc: Document, data: bytes) -> None:
    """Mutates `doc` in place with extraction results and status."""
    if doc.kind in IMAGING_KINDS:
        doc.extracted_data = {"note": "Imaging stored for clinician review. AI image analysis is not enabled yet."}
        return
    meta: dict = {}
    fields: list[dict] = []
    try:
        text = extract_text(data, doc.content_type, meta, fields)
        result: dict = {"extraction": meta}
        if fields:
            result["fields"] = fields
        if text:
            doc.extracted_text = text
            doc.status = ProcessingStatus.text_extracted
        if text and doc.kind == DocumentKind.lab_report:
            labs = extract_lab_values(text, fields)
            if labs:
                result["labs"] = labs
                doc.status = ProcessingStatus.analyzed
        doc.extracted_data = result
    except Exception as exc:
        log.exception("Document processing failed")
        doc.status = ProcessingStatus.failed
        doc.extracted_data = {"error": str(exc)}
    finally:
        from medassist.observability import track

        track("document_processed", kind=doc.kind.value, content_type=doc.content_type,
              status=doc.status.value, engine=meta.get("engine", "none"), pages=meta.get("pages", 0))
