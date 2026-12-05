"""Chunk an approved KnowledgeDocument (kb/chunking.py) and (un)index it in the vector store."""
from __future__ import annotations

from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore

from medassist.db.models import KnowledgeDocument, KnowledgeSource
from medassist.kb.chunking import chunk_markdown
from medassist.kb.conditions import applies_to_line
from medassist.kb.topics import classify

SPECIALTY_TO_KB = {"rheumatoid_arthritis": "ra", "lung_cancer": "lung"}


def kb_for(src: KnowledgeSource) -> str:
    return SPECIALTY_TO_KB.get(src.specialty, "general")


def build_chunks(doc: KnowledgeDocument, src: KnowledgeSource) -> tuple[list[str], list[Document]]:
    """Chunks of one page: "<title> — <heading path>", the "[Applies to: …]" line when the part is about one
    condition, then the text."""
    ids, chunks = [], []
    for piece in chunk_markdown(doc.content_markdown, src.doc_type):
        prefix = f"{doc.title} — {piece.heading}" if piece.heading else doc.title
        line = applies_to_line(piece.conditions)
        chunks.append(
            Document(
                page_content=f"{prefix}\n{line}\n\n{piece.text}" if line else f"{prefix}\n\n{piece.text}",
                metadata={
                    "kb": kb_for(src),
                    "specialty": src.specialty,
                    "topic": classify(piece.heading, piece.text, src.doc_type),
                    "section": piece.section,
                    "conditions": ", ".join(piece.conditions),
                    "source_code": src.source_code,
                    "source": src.publisher,
                    "publisher": src.publisher,
                    "title": doc.title,
                    "url": doc.url,
                    "doc_type": src.doc_type,
                    "tier": src.tier,
                    "audience": src.audience,
                    "language": doc.language,
                    "publication_date": doc.publication_date or "",
                    "year": (doc.publication_date or "")[:4],
                    "last_crawled_at": doc.last_crawled_at.date().isoformat() if doc.last_crawled_at else "",
                    "document_id": doc.id,
                    "version": doc.version,
                    **({"page": piece.page} if piece.page else {}),
                },
            )
        )
        ids.append(f"{src.source_code}:{doc.id}:{len(ids)}")
    return ids, chunks


def index_document(doc: KnowledgeDocument, src: KnowledgeSource, vs: VectorStore) -> int:
    ids, chunks = build_chunks(doc, src)
    if chunks:
        vs.add_documents(chunks, ids=ids)
    doc.indexed_chunk_ids = ids
    return len(ids)


def unindex_document(doc: KnowledgeDocument, vs: VectorStore) -> None:
    if doc.indexed_chunk_ids:
        vs.delete(ids=list(doc.indexed_chunk_ids))
    doc.indexed_chunk_ids = []
