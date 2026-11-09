"""Azure AI Document Intelligence: OCR + layout → Markdown (headings, tables, Arabic and English).

Used for patient uploads (scanned lab reports, photos of documents) and, optionally, for guideline PDFs
in the knowledge base, where preserved headings and tables give better chunks than plain PDF text.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from functools import lru_cache

from medassist.config import get_settings

log = logging.getLogger(__name__)

SUPPORTED_TYPES = {
    "application/pdf", "image/jpeg", "image/png", "image/bmp", "image/tiff", "image/heif",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}


@dataclass
class LayoutResult:
    markdown: str
    pages: int
    tables: int
    languages: list[str]                      # only filled if the "languages" add-on is requested (it is not)
    key_value_pairs: list[dict] = field(default_factory=list)  # [{"key", "value", "confidence"}]


def is_enabled() -> bool:
    return get_settings().docintel_enabled


def supports(content_type: str) -> bool:
    return content_type in SUPPORTED_TYPES


@lru_cache
def _client():
    from azure.ai.documentintelligence import DocumentIntelligenceClient

    from medassist.azure_auth import key_or_entra

    s = get_settings()
    return DocumentIntelligenceClient(s.azure_docintel_endpoint, key_or_entra(s.azure_docintel_key))


def analyze(data: bytes, client=None, *, key_value_pairs: bool = False) -> LayoutResult:
    """Run the layout model and return Markdown. Raises on service errors (callers decide the fallback).

    key_value_pairs=True requests the `keyValuePairs` add-on (the v4 replacement for the retired
    prebuilt-document model): label → value fields such as "Patient name: …" or "Collection date: …".
    """
    from azure.ai.documentintelligence.models import (
        AnalyzeDocumentRequest,
        DocumentAnalysisFeature,
        DocumentContentFormat,
    )

    kwargs = {"output_content_format": DocumentContentFormat.MARKDOWN}
    if key_value_pairs:
        kwargs["features"] = [DocumentAnalysisFeature.KEY_VALUE_PAIRS]
    poller = (client or _client()).begin_analyze_document(
        get_settings().azure_docintel_model, AnalyzeDocumentRequest(bytes_source=data), **kwargs
    )
    result = poller.result()
    langs = sorted({lang.locale for lang in (getattr(result, "languages", None) or []) if getattr(lang, "locale", None)})
    return LayoutResult(
        markdown=result.content or "",
        pages=len(result.pages or []),
        tables=len(result.tables or []),
        languages=langs,
        key_value_pairs=_pairs(getattr(result, "key_value_pairs", None) or []),
    )


def _pairs(raw) -> list[dict]:
    out = []
    for kv in raw:
        key = " ".join((getattr(kv.key, "content", "") or "").split()).rstrip(":").strip() if kv.key else ""
        value = " ".join((getattr(kv.value, "content", "") or "").split()) if kv.value else ""
        if key:
            out.append({"key": key, "value": value, "confidence": round(float(kv.confidence or 0), 3)})
    return out
