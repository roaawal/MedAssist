"""Ingest curated knowledge into a KB.

Layout:  data/knowledge/<kb>/*.pdf|*.md|*.txt
         data/knowledge/<kb>/sources.json   (optional citation metadata per file)

sources.json example:
{
  "acr_ra_guideline_2021.pdf": {"title": "2021 ACR Guideline for the Treatment of RA",
                                "publisher": "American College of Rheumatology", "year": 2021,
                                "url": "https://...", "doc_type": "guideline"}
}

Files are cut by the same chunker as the scheduled pipeline (kb/chunking.py): by heading, tables kept whole or
split by rows, small sections merged, references left out. A PDF is read as one text with its page numbers kept,
so a chunk can run across a page break and still cite the page it starts on.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from langchain_core.documents import Document

from medassist.config import get_settings
from medassist.kb.chunking import chunk_markdown
from medassist.kb.conditions import applies_to_line
from medassist.rag.vectorstore import KB, get_vectorstore

SUPPORTED = {".pdf", ".md", ".txt"}


def _read(path: Path) -> str:
    """The file as Markdown; a PDF's pages are marked "<!-- page N -->" (kept by the chunker as the chunk's page)."""
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        return "\n\n".join(f"<!-- page {i + 1} -->\n{(page.extract_text() or '').strip()}"
                           for i, page in enumerate(reader.pages))
    return path.read_text(encoding="utf-8")


def load_kb_documents(kb: KB, root: Path | None = None) -> list[Document]:
    """One Document per file (its whole text) with the citation details from sources.json."""
    folder = (root or Path(get_settings().knowledge_dir)) / kb
    meta_file = folder / "sources.json"
    meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {}
    docs: list[Document] = []
    for path in sorted(folder.rglob("*")):
        if path.suffix.lower() not in SUPPORTED or path.name.lower() == "readme.md":
            continue
        text = _read(path)
        if not text.strip():
            continue
        file_meta = meta.get(path.name, {})
        docs.append(Document(page_content=text, metadata={
            "kb": kb,
            "source_file": path.name,
            "title": file_meta.get("title", path.stem.replace("_", " ")),
            "publisher": file_meta.get("publisher", ""),
            "year": file_meta.get("year", ""),
            "url": file_meta.get("url", ""),
            "doc_type": file_meta.get("doc_type", "reference"),
        }))
    return docs


def chunk(docs: list[Document]) -> list[Document]:
    out: list[Document] = []
    for d in docs:
        for piece in chunk_markdown(d.page_content, d.metadata.get("doc_type", "")):
            title = d.metadata.get("title", "")
            head = f"{title} — {piece.heading}" if piece.heading else title
            line = applies_to_line(piece.conditions)
            meta = {**d.metadata, "section": piece.section, **({"page": piece.page} if piece.page else {})}
            out.append(Document(page_content=f"{head}\n{line}\n\n{piece.text}" if line else f"{head}\n\n{piece.text}",
                                metadata=meta))
    return out


def ingest(kb: KB, root: Path | None = None) -> int:
    chunks = chunk(load_kb_documents(kb, root))
    if not chunks:
        return 0
    ids = [
        hashlib.sha1(f"{c.metadata['source_file']}|{c.metadata.get('page')}|{c.page_content}".encode()).hexdigest()
        for c in chunks
    ]
    # Deduplicate identical chunks (same id) before upserting.
    unique = dict(zip(ids, chunks))
    get_vectorstore(kb).add_documents(list(unique.values()), ids=list(unique.keys()))
    return len(unique)
