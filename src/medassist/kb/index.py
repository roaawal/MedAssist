"""Chunk an approved KnowledgeDocument and (un)index it in the vector store."""
from __future__ import annotations

from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

from medassist.db.models import KnowledgeDocument, KnowledgeSource
from medassist.kb.extract import split_sections
from medassist.kb.topics import classify

SPECIALTY_TO_KB = {"rheumatoid_arthritis": "ra"}

_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1200, chunk_overlap=150, separators=["\n\n", "\n", ". ", "۔ ", "، ", " ", ""]
)


def kb_for(src: KnowledgeSource) -> str:
    return SPECIALTY_TO_KB.get(src.specialty, "general")


def build_chunks(doc: KnowledgeDocument, src: KnowledgeSource) -> tuple[list[str], list[Document]]:
    ids, chunks = [], []
    for heading, body in split_sections(doc.content_markdown):
        topic = classify(heading, body, src.doc_type)
        for piece in _splitter.split_text(body):
            prefix = f"{doc.title} — {heading}" if heading else doc.title
            chunks.append(
                Document(
                    page_content=f"{prefix}\n\n{piece}",
                    metadata={
                        "kb": kb_for(src),
                        "specialty": src.specialty,
                        "topic": topic,
                        "section": heading,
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
