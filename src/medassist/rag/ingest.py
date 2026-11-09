"""Ingest curated knowledge into a KB.

Layout:  data/knowledge/<kb>/*.pdf|*.md|*.txt
         data/knowledge/<kb>/sources.json   (optional citation metadata per file)

sources.json example:
{
  "acr_ra_guideline_2021.pdf": {"title": "2021 ACR Guideline for the Treatment of RA",
                                "publisher": "American College of Rheumatology", "year": 2021,
                                "url": "https://...", "doc_type": "guideline"}
}
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from medassist.config import get_settings
from medassist.rag.vectorstore import KB, get_vectorstore

SUPPORTED = {".pdf", ".md", ".txt"}


def _load_file(path: Path) -> list[Document]:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        return [
            Document(page_content=page.extract_text() or "", metadata={"page": i + 1})
            for i, page in enumerate(reader.pages)
        ]
    return [Document(page_content=path.read_text(encoding="utf-8"), metadata={})]


def load_kb_documents(kb: KB, root: Path | None = None) -> list[Document]:
    folder = (root or Path(get_settings().knowledge_dir)) / kb
    meta_file = folder / "sources.json"
    meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {}
    docs: list[Document] = []
    for path in sorted(folder.rglob("*")):
        if path.suffix.lower() not in SUPPORTED or path.name.lower() == "readme.md":
            continue
        file_meta = meta.get(path.name, {})
        for d in _load_file(path):
            if not d.page_content.strip():
                continue
            d.metadata.update(
                {
                    "kb": kb,
                    "source_file": path.name,
                    "title": file_meta.get("title", path.stem.replace("_", " ")),
                    "publisher": file_meta.get("publisher", ""),
                    "year": file_meta.get("year", ""),
                    "url": file_meta.get("url", ""),
                    "doc_type": file_meta.get("doc_type", "reference"),
                }
            )
            docs.append(d)
    return docs


def chunk(docs: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200, chunk_overlap=150, separators=["\n\n", "\n", ". ", "۔ ", "، ", " ", ""]
    )
    return splitter.split_documents(docs)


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
