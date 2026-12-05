"""Vector store access. Two knowledge bases: `general` and `ra`.

Chroma for local development; Azure AI Search (hybrid + semantic ranker) for the Azure deployment.
Both expose the same LangChain VectorStore interface used by indexing and retrieval.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Literal

from langchain_core.vectorstores import VectorStore

from medassist.config import get_settings
from medassist.llm import get_embeddings

KB = Literal["general", "ra", "lung"]
COLLECTIONS: dict[str, str] = {"general": "general_medical_kb", "ra": "rheumatoid_arthritis_kb", "lung": "lung_cancer_kb"}
AZURE_INDEX_SUFFIX: dict[str, str] = {"general": "general-kb", "ra": "ra-kb", "lung": "lung-kb"}


@lru_cache
def get_vectorstore(kb: KB) -> VectorStore:
    s = get_settings()
    if s.vector_backend == "azure_search":
        from medassist.azure_auth import key_or_entra
        from medassist.rag.azure_search import AzureAISearchStore

        if not s.azure_search_endpoint:
            raise RuntimeError("VECTOR_BACKEND=azure_search needs AZURE_SEARCH_ENDPOINT")
        return AzureAISearchStore(
            endpoint=s.azure_search_endpoint,
            index_name=f"{s.azure_search_index_prefix}-{AZURE_INDEX_SUFFIX[kb]}",
            embeddings=get_embeddings(),
            credential=key_or_entra(s.azure_search_key),
            semantic_ranker=s.azure_search_semantic_ranker,
        )
    from langchain_chroma import Chroma

    return Chroma(collection_name=COLLECTIONS[kb], embedding_function=get_embeddings(),
                  persist_directory=s.chroma_persist_dir)
