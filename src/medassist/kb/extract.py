"""Turn fetched bytes into clean Markdown (headings preserved for topic tagging)."""
from __future__ import annotations

import io
import re
from dataclasses import dataclass
from urllib.parse import urljoin, urldefrag

_HREF = re.compile(r"""href\s*=\s*["']([^"'#]+)""", re.IGNORECASE)


@dataclass
class Extracted:
    title: str
    markdown: str
    publication_date: str | None = None
    language: str = "en"


def html_to_markdown(html: str, url: str) -> Extracted:
    import trafilatura

    md = trafilatura.extract(
        html, url=url, output_format="markdown", include_tables=True, include_links=False,
        include_comments=False, favor_precision=True,
    ) or ""
    meta = trafilatura.extract_metadata(html, default_url=url)
    title = (getattr(meta, "title", None) or "").strip()
    date = getattr(meta, "date", None)
    lang = "ar" if re.search(r"<html[^>]+lang=[\"']ar", html[:2000], re.IGNORECASE) else "en"
    return Extracted(title=title, markdown=normalize(md), publication_date=date, language=lang)


def pdf_to_markdown(data: bytes) -> Extracted:
    """Azure Document Intelligence (keeps headings + tables) when configured, else pypdf."""
    from pypdf import PdfReader

    from medassist.config import get_settings
    from medassist.documents import docintel

    reader = PdfReader(io.BytesIO(data))
    title = (reader.metadata.title if reader.metadata and reader.metadata.title else "") or ""
    if docintel.is_enabled() and get_settings().docintel_for_kb_pdfs:
        try:
            res = docintel.analyze(data)
            if res.markdown.strip():
                return Extracted(title=title.strip(), markdown=normalize(res.markdown))
        except Exception as exc:
            import logging

            logging.getLogger(__name__).warning("Document Intelligence failed for KB PDF, using pypdf: %s", exc)
    pages = [f"<!-- page {i + 1} -->\n{(p.extract_text() or '').strip()}" for i, p in enumerate(reader.pages)]
    return Extracted(title=title.strip(), markdown=normalize("\n\n".join(pages)))


def normalize(text: str) -> str:
    text = text.replace("\r\n", "\n")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def find_links(html: str, base_url: str, pattern: str) -> list[str]:
    rx = re.compile(pattern, re.IGNORECASE)
    seen, out = set(), []
    for href in _HREF.findall(html):
        url = urldefrag(urljoin(base_url, href.strip()))[0]
        if url.startswith("http") and rx.search(url) and url not in seen and url.rstrip("/") != base_url.rstrip("/"):
            seen.add(url)
            out.append(url)
    return out


def split_sections(markdown: str) -> list[tuple[str, str]]:
    """Split on Markdown headings → [(heading, body)]. Text before the first heading gets heading ''."""
    sections: list[tuple[str, str]] = []
    heading, buf = "", []
    for line in markdown.splitlines():
        m = re.match(r"^#{1,4}\s+(.*)", line)
        if m:
            if "".join(buf).strip():
                sections.append((heading, "\n".join(buf).strip()))
            heading, buf = m.group(1).strip(), []
        else:
            buf.append(line)
    if "".join(buf).strip():
        sections.append((heading, "\n".join(buf).strip()))
    return sections
