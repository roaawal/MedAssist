"""Live web search restricted to trusted medical publishers."""
from __future__ import annotations

import logging

from medassist.config import get_settings
from medassist.rag.retriever import Source

log = logging.getLogger(__name__)

TRUSTED_DOMAINS = [
    "who.int", "cdc.gov", "nih.gov", "medlineplus.gov", "ncbi.nlm.nih.gov", "nhs.uk", "mayoclinic.org",
    "clevelandclinic.org", "rheumatology.org", "eular.org", "nice.org.uk", "arthritis.org", "versusarthritis.org",
    "mohp.gov.eg",
]


def web_search(query: str, max_results: int = 4) -> list[Source]:
    s = get_settings()
    if not s.web_search_enabled:
        return []
    try:
        from tavily import TavilyClient

        res = TavilyClient(api_key=s.tavily_api_key).search(
            query=query, max_results=max_results, include_domains=TRUSTED_DOMAINS, search_depth="advanced"
        )
    except Exception as exc:
        log.warning("Web search failed: %s", exc)
        return []
    return [
        Source(title=r.get("title", ""), snippet=r.get("content", ""), url=r.get("url", ""), origin="web")
        for r in res.get("results", [])
    ]
