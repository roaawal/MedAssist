"""Source registry: the approved list of knowledge sources (data/sources/<specialty>_sources.csv).

The CSV was generated from the team's RA.xlsx. Edit the CSV (or regenerate it) to add, disable or pin sources.
Columns beyond the original sheet:
  enabled         yes/no
  follow_pattern  regex; links on the page matching it are fetched as extra pages (e.g. NHS sub-pages)
  max_pages       cap on pages for this source (including the start page)
  pinned_setid    DailyMed set ID to pin a specific manufacturer label
  refresh_days    override the default refresh interval for the doc_type
  local_file      a file in data/sources/files/ to use instead of downloading `url` (publishers that block
                  automated access: download the PDF yourself, check its licence, drop it there). `url` stays the
                  citation link. Goes through the same extraction, versioning, review and indexing.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from medassist.config import PROJECT_ROOT
from medassist.db.models import KnowledgeSource, ReusePolicy

REGISTRY_DIR = PROJECT_ROOT / "data" / "sources"
LOCAL_FILES_DIR = REGISTRY_DIR / "files"

POLICY_FROM_SHEET = {
    "likely-yes": ReusePolicy.ingest,
    "verify": ReusePolicy.ingest_after_review,
    "link-out": ReusePolicy.link_only,
}

# Checking intervals (days). Cheap because unchanged pages are detected with ETag / Last-Modified / hash.
DEFAULT_REFRESH_DAYS = {
    "guideline": 7, "guideline_pdf": 7,
    "drug_label": 7, "drug_info": 7,
    "lab_test": 30, "lab_test_index": 30,
    "overview": 30, "fact_sheet": 30, "diagnosis_treatment": 30,
    "review": 30,
}


@dataclass
class SourceSpec:
    code: str
    specialty: str
    tier: str
    title: str
    publisher: str
    url: str
    doc_type: str
    audience: str
    license_note: str
    reuse_policy: ReusePolicy
    notes: str = ""
    enabled: bool = True
    follow_pattern: str = ""
    max_pages: int = 1
    pinned_setid: str = ""
    refresh_days: int = 30
    local_file: str = ""


def local_file_path(name: str) -> Path:
    path = Path(name)
    return path if path.is_absolute() else LOCAL_FILES_DIR / path


def load_registry(path: Path) -> list[SourceSpec]:
    specs = []
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if not row.get("id"):
                continue
            policy = POLICY_FROM_SHEET.get(row.get("reuse_initial_guess", "").strip(), ReusePolicy.link_only)
            doc_type = row["doc_type"].strip()
            specs.append(
                SourceSpec(
                    code=row["id"].strip(),
                    specialty=row["condition"].strip(),
                    tier=row["tier"].strip(),
                    title=row["title"].strip(),
                    publisher=row["publisher"].strip(),
                    url=row["url"].strip(),
                    doc_type=doc_type,
                    audience=row["audience"].strip(),
                    license_note=row.get("license_note", "").strip(),
                    reuse_policy=policy,
                    notes=row.get("notes", "").strip(),
                    enabled=row.get("enabled", "yes").strip().lower() not in ("no", "false", "0"),
                    follow_pattern=row.get("follow_pattern", "").strip(),
                    max_pages=int(row.get("max_pages") or 1),
                    pinned_setid=row.get("pinned_setid", "").strip(),
                    refresh_days=int(row.get("refresh_days") or DEFAULT_REFRESH_DAYS.get(doc_type, 30)),
                    local_file=(row.get("local_file") or "").strip(),
                )
            )
    return specs


def registry_files() -> list[Path]:
    """Every source registry: data/sources/<specialty>_sources.csv (RA, lung cancer, ...)."""
    return sorted(REGISTRY_DIR.glob("*_sources.csv"))


def load_all_registries() -> list[SourceSpec]:
    return [spec for path in registry_files() for spec in load_registry(path)]


def sync_registry(db: Session, specs: list[SourceSpec]) -> list[KnowledgeSource]:
    """Upsert registry rows into kb_sources (the CSV is the source of truth for metadata)."""
    out = []
    for sp in specs:
        src = db.scalar(select(KnowledgeSource).where(KnowledgeSource.source_code == sp.code))
        if src is None:
            src = KnowledgeSource(source_code=sp.code)
            db.add(src)
        src.specialty, src.tier, src.title, src.publisher = sp.specialty, sp.tier, sp.title, sp.publisher
        src.url, src.doc_type, src.audience, src.license_note = sp.url, sp.doc_type, sp.audience, sp.license_note
        src.reuse_policy, src.refresh_days, src.enabled = sp.reuse_policy, sp.refresh_days, sp.enabled
        out.append(src)
    db.flush()
    return out
