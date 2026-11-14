"""Azure AI Search vector store (direct SDK, no langchain-community).

Index design
- `content` (full-text, BM25) + `content_vector` (HNSW, cosine) → hybrid search in one query.
- Optional semantic ranker on top (`AZURE_SEARCH_SEMANTIC_RANKER=true`, Basic tier or higher).
- Provenance fields are first-class and filterable (specialty, topic, source_code, doc_type, audience,
  language, version…), so retrieval can be restricted, e.g. topic eq 'medication_safety'.
- The index is created on first write if it does not exist; the vector size is probed from the embeddings.
"""
from __future__ import annotations

import logging
import time
import re
from typing import Any, Iterable

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStore

log = logging.getLogger(__name__)

VECTOR_PROFILE = "hnsw-cosine"
SEMANTIC_CONFIG = "medassist-semantic"
# 402/403 = the ranker is refused (free monthly quota used up, or plan without it). Stop asking for a while.
RANKER_REFUSED = (402, 403)
RANKER_PAUSE_SECONDS = 3600

# metadata keys stored as their own filterable / facetable fields
FILTER_FIELDS = ("specialty", "topic", "source_code", "publisher", "doc_type", "tier", "audience", "language", "kb")
TEXT_FIELDS = ("title", "section")
PLAIN_FIELDS = ("url", "publication_date", "year", "last_crawled_at")
INT_FIELDS = ("document_id", "version", "page")


def _fallback_event(reason: str, *, status: int | None, index: str) -> None:
    from medassist.observability import track

    track("semantic_ranker_fallback", reason=reason, status=status or 0, index=index)


def to_key(doc_id: str) -> str:
    """Azure document keys allow only letters, digits, '_', '-', '='. Ours look like 'S005:12:3'."""
    return re.sub(r"[^A-Za-z0-9_\-=]", "_", doc_id)


def build_index(name: str, dimensions: int, semantic: bool):
    from azure.search.documents.indexes.models import (
        HnswAlgorithmConfiguration,
        SearchableField,
        SearchField,
        SearchFieldDataType,
        SearchIndex,
        SemanticConfiguration,
        SemanticField,
        SemanticPrioritizedFields,
        SemanticSearch,
        SimpleField,
        VectorSearch,
        VectorSearchProfile,
    )

    fields = [
        SimpleField(name="id", type=SearchFieldDataType.String, key=True, filterable=True),
        SearchableField(name="content", type=SearchFieldDataType.String, analyzer_name="standard.lucene"),
        SearchField(
            name="content_vector",
            type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
            searchable=True,
            vector_search_dimensions=dimensions,
            vector_search_profile_name=VECTOR_PROFILE,
        ),
        *[SearchableField(name=f, type=SearchFieldDataType.String) for f in TEXT_FIELDS],
        *[SimpleField(name=f, type=SearchFieldDataType.String, filterable=True, facetable=True) for f in FILTER_FIELDS],
        *[SimpleField(name=f, type=SearchFieldDataType.String) for f in PLAIN_FIELDS],
        *[SimpleField(name=f, type=SearchFieldDataType.Int32, filterable=True) for f in INT_FIELDS],
    ]
    vector_search = VectorSearch(
        algorithms=[HnswAlgorithmConfiguration(name="hnsw")],
        profiles=[VectorSearchProfile(name=VECTOR_PROFILE, algorithm_configuration_name="hnsw")],
    )
    semantic_search = None
    if semantic:
        semantic_search = SemanticSearch(
            configurations=[
                SemanticConfiguration(
                    name=SEMANTIC_CONFIG,
                    prioritized_fields=SemanticPrioritizedFields(
                        title_field=SemanticField(field_name="title"),
                        content_fields=[SemanticField(field_name="content")],
                        keywords_fields=[SemanticField(field_name="section"), SemanticField(field_name="topic")],
                    ),
                )
            ]
        )
    return SearchIndex(name=name, fields=fields, vector_search=vector_search, semantic_search=semantic_search)


def to_search_doc(doc_id: str, doc: Document, vector: list[float]) -> dict:
    m = doc.metadata
    out: dict[str, Any] = {"id": to_key(doc_id), "content": doc.page_content, "content_vector": vector}
    for f in FILTER_FIELDS + TEXT_FIELDS + PLAIN_FIELDS:
        if m.get(f) not in (None, ""):
            out[f] = str(m[f])
    for f in INT_FIELDS:
        if m.get(f) not in (None, ""):
            try:
                out[f] = int(m[f])
            except (TypeError, ValueError):
                pass
    return out


def from_search_doc(r: dict) -> Document:
    meta = {k: r[k] for k in FILTER_FIELDS + TEXT_FIELDS + PLAIN_FIELDS + INT_FIELDS if r.get(k) is not None}
    return Document(page_content=r.get("content", ""), metadata=meta)


class AzureAISearchStore(VectorStore):
    def __init__(self, endpoint: str, index_name: str, embeddings: Embeddings, credential,
                 semantic_ranker: bool = True, index_client=None, search_client=None):
        self.endpoint = endpoint
        self.index_name = index_name
        self._embeddings = embeddings
        self.credential = credential
        self.semantic_ranker = semantic_ranker
        self._ranker_paused_until = 0.0
        self._index_client = index_client
        self._search_client = search_client
        self._index_ready = False

    # ---- clients ----
    @property
    def embeddings(self) -> Embeddings:
        return self._embeddings

    @property
    def index_client(self):
        if self._index_client is None:
            from azure.search.documents.indexes import SearchIndexClient

            self._index_client = SearchIndexClient(self.endpoint, self.credential)
        return self._index_client

    @property
    def search_client(self):
        if self._search_client is None:
            from azure.search.documents import SearchClient

            self._search_client = SearchClient(self.endpoint, self.index_name, self.credential)
        return self._search_client

    def ensure_index(self) -> None:
        if self._index_ready:
            return
        from azure.core.exceptions import ResourceNotFoundError

        try:
            self.index_client.get_index(self.index_name)
        except ResourceNotFoundError:
            dims = len(self._embeddings.embed_query("dimension probe"))
            self.index_client.create_index(build_index(self.index_name, dims, self.semantic_ranker))
            log.info("Created Azure AI Search index %s (%d dims)", self.index_name, dims)
        self._index_ready = True

    # ---- writes ----
    def add_documents(self, documents: list[Document], ids: list[str] | None = None, **kwargs: Any) -> list[str]:
        if not documents:
            return []
        ids = ids or [str(i) for i in range(len(documents))]
        self.ensure_index()
        vectors = self._embeddings.embed_documents([d.page_content for d in documents])
        batch = [to_search_doc(i, d, v) for i, d, v in zip(ids, documents, vectors)]
        for start in range(0, len(batch), 500):  # service limit: 1000 actions / 16 MB per request
            results = self.search_client.merge_or_upload_documents(batch[start:start + 500])
            failed = [r.key for r in results if not r.succeeded]
            if failed:
                raise RuntimeError(f"Azure AI Search rejected {len(failed)} documents, e.g. {failed[:3]}")
        return ids

    def add_texts(self, texts: Iterable[str], metadatas: list[dict] | None = None, *, ids: list[str] | None = None,
                  **kwargs: Any) -> list[str]:
        texts = list(texts)
        metadatas = metadatas or [{} for _ in texts]
        return self.add_documents([Document(page_content=t, metadata=m) for t, m in zip(texts, metadatas)], ids=ids)

    def delete(self, ids: list[str] | None = None, **kwargs: Any) -> bool | None:
        if not ids:
            return True
        self.ensure_index()
        self.search_client.delete_documents([{"id": to_key(i)} for i in ids])
        return True

    # ---- reads ----
    def search_with_scores(self, query: str, k: int = 4, filter: str | None = None) -> list[tuple[Document, float]]:
        """Hybrid (BM25 + vector) search, re-ranked by the semantic ranker when enabled.

        Scores are normalised to roughly 0..1: semantic reranker score / 4, otherwise the raw RRF score.

        The semantic ranker never takes retrieval down:
        1. `semantic_error_mode="partial"`: if ranking fails (overloaded, timeout), Azure still returns the hybrid results.
        2. If the request itself is rejected (monthly free quota used up, ranker not enabled on the service), it is
           retried once without the ranker.
        Either case emits a `semantic_ranker_fallback` event to Application Insights.
        """
        from azure.core.exceptions import HttpResponseError
        from azure.search.documents.models import VectorizedQuery

        vector = self._embeddings.embed_query(query)
        base: dict[str, Any] = dict(
            search_text=query,
            vector_queries=[VectorizedQuery(vector=vector, k_nearest_neighbors=max(k, 50), fields="content_vector")],
            top=k,
            filter=filter,
            select=["content", *FILTER_FIELDS, *TEXT_FIELDS, *PLAIN_FIELDS, *INT_FIELDS],
        )
        if not self.semantic_ranker or time.monotonic() < self._ranker_paused_until:
            return self._collect(self.search_client.search(**base))

        semantic = dict(base, query_type="semantic", semantic_configuration_name=SEMANTIC_CONFIG,
                        semantic_error_mode="partial", semantic_max_wait_in_milliseconds=2000)
        try:
            raw = list(self.search_client.search(**semantic))
        except HttpResponseError as exc:
            if exc.status_code in RANKER_REFUSED:
                self._ranker_paused_until = time.monotonic() + RANKER_PAUSE_SECONDS
                log.warning("Semantic ranker refused (%s, quota used up or not on this plan); searching without it "
                            "for the next %d minutes", exc.status_code, RANKER_PAUSE_SECONDS // 60)
            else:
                log.warning("Semantic ranker request rejected (%s); retrying without it", exc.status_code)
            _fallback_event("rejected", status=exc.status_code, index=self.index_name)
            return self._collect(self.search_client.search(**base))
        if raw and all(r.get("@search.reranker_score") is None for r in raw):
            _fallback_event("partial", status=200, index=self.index_name)  # ranking skipped, base results returned
        return self._collect(raw)

    @staticmethod
    def _collect(results) -> list[tuple[Document, float]]:
        out = []
        for r in results:
            reranker = r.get("@search.reranker_score")
            score = reranker / 4.0 if reranker is not None else float(r.get("@search.score", 0.0))
            out.append((from_search_doc(r), score))
        return out

    def similarity_search_with_relevance_scores(self, query: str, k: int = 4, **kwargs: Any):
        return self.search_with_scores(query, k=k, filter=kwargs.get("filter"))

    def similarity_search(self, query: str, k: int = 4, **kwargs: Any) -> list[Document]:
        return [d for d, _ in self.search_with_scores(query, k=k, filter=kwargs.get("filter"))]

    @classmethod
    def from_texts(cls, texts, embedding, metadatas=None, **kwargs):  # required by the VectorStore ABC
        raise NotImplementedError("Create AzureAISearchStore via medassist.rag.vectorstore.get_vectorstore()")
