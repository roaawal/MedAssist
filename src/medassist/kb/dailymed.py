"""DailyMed (NLM) official drug labels via the public REST API – no page scraping needed.

API docs: https://dailymed.nlm.nih.gov/dailymed/app-support-web-services.cfm
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from urllib.parse import parse_qs, urlparse

from medassist.kb.extract import normalize
from medassist.kb.fetch import Fetcher

API = "https://dailymed.nlm.nih.gov/dailymed/services/v2"
NS = {"v3": "urn:hl7-org:v3"}

# Label sections most useful for patient-facing RA answers (matched on section title).
KEEP_SECTIONS = re.compile(
    r"boxed warning|indications|dosage and administration|contraindications|warnings|precautions|"
    r"adverse reactions|drug interactions|use in specific populations|pregnancy|lactation|"
    r"patient counseling|medication guide|information for patients",
    re.IGNORECASE,
)


@dataclass
class Label:
    setid: str
    title: str
    published_date: str
    spl_version: int
    xml: bytes

    @property
    def url(self) -> str:
        return f"https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid={self.setid}"


def is_dailymed_search(url: str) -> bool:
    return "dailymed.nlm.nih.gov" in url and "query=" in url


def drug_from_search_url(url: str) -> str:
    return parse_qs(urlparse(url).query).get("query", [""])[0]


def preferred_terms(registry_title: str) -> list[str]:
    """'Adalimumab (Humira) official label' → ['HUMIRA']; generic names → prefer oral tablets."""
    m = re.search(r"\(([^)]+)\)", registry_title)
    return [m.group(1).strip().upper()] if m else ["TABLET"]


def find_latest_setid(fetcher: Fetcher, drug: str, prefer: list[str] | None = None) -> tuple[str, dict] | None:
    """Most recently published label, preferring titles that contain one of `prefer` (brand / dosage form).
    Pin a setid in the registry to fix a specific manufacturer label permanently."""
    res = fetcher.get(f"{API}/spls.json?drug_name={drug}&pagesize=100")
    if not res.ok:
        raise RuntimeError(f"DailyMed search failed: {res.error}")
    import json

    data = json.loads(res.content).get("data", [])
    if not data:
        return None
    from datetime import datetime

    def _d(x):
        try:
            return datetime.strptime(x.get("published_date", ""), "%b %d, %Y")
        except ValueError:
            return datetime.min

    preferred = [x for x in data if any(p in x.get("title", "").upper() for p in (prefer or []))]
    best = max(preferred or data, key=_d)
    return best["setid"], best


def fetch_label(fetcher: Fetcher, setid: str) -> Label:
    res = fetcher.get(f"{API}/spls/{setid}.xml")
    if not res.ok:
        raise RuntimeError(f"DailyMed SPL fetch failed: {res.error}")
    root = ET.fromstring(res.content)
    title = " ".join("".join(root.find("v3:title", NS).itertext()).split()) if root.find("v3:title", NS) is not None else setid
    m = re.search(r"needed to use (.+?) safely", title, re.IGNORECASE)
    if m:  # "These highlights do not include … needed to use HUMIRA safely …" → readable citation title
        title = f"{m.group(1).strip().title()} – Prescribing Information (DailyMed)"
    eff = root.find("v3:effectiveTime", NS)
    ver = root.find("v3:versionNumber", NS)
    return Label(
        setid=setid,
        title=title,
        published_date=eff.get("value", "")[:8] if eff is not None else "",
        spl_version=int(ver.get("value", 0)) if ver is not None else 0,
        xml=res.content,
    )


def _text(el) -> str:
    return " ".join("".join(el.itertext()).split())


def _title(sec) -> str:
    t = sec.find("v3:title", NS)
    return _text(t) if t is not None else ""


def _tag(el) -> str:
    return el.tag.rsplit("}", 1)[-1]


def _cell(el) -> str:
    return _text(el).replace("|", "/")


def _table(table) -> str:
    """An SPL table as a Markdown table (first row = header). A cell spanning several columns keeps its text in the
    first of them; a cell spanning several rows is repeated in each, so every row makes sense on its own once the
    table is split. The caption goes above it, so a chunk holding the table says what the table is."""
    def span(td, name: str) -> int:
        try:
            return max(int(td.get(name) or 1), 1)
        except ValueError:
            return 1

    rows: list[list[str]] = []
    carry: dict[int, list] = {}  # column → [text, rows still to fill] from a rowspan above
    for tr in table.iter(f"{{{NS['v3']}}}tr"):
        tds = iter([td for td in tr if _tag(td) in ("td", "th")])
        cells: list[str] = []
        while True:
            col = len(cells)
            if col in carry:
                cells.append(carry[col][0])
                carry[col][1] -= 1
                if not carry[col][1]:
                    del carry[col]
                continue
            td = next(tds, None)
            if td is None:
                if any(c > col for c in carry):
                    cells.append("")
                    continue
                break
            text, rowspan = _cell(td), span(td, "rowspan")
            for k in range(span(td, "colspan")):
                cells.append(text if k == 0 else "")
                if rowspan > 1:
                    carry[col + k] = [text if k == 0 else "", rowspan - 1]
        if any(cells):
            rows.append(cells)
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    lines = ["| " + " | ".join(rows[0]) + " |", "|" + " --- |" * width]
    lines += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    caption = table.find("v3:caption", NS)
    return ((_text(caption) + "\n\n") if caption is not None and _text(caption) else "") + "\n".join(lines)


def _blocks(el) -> list[str]:
    """Paragraphs, list items and tables of an SPL <text> element, each as one Markdown block."""
    out: list[str] = []
    inline = " ".join((el.text or "").split())
    for child in el:
        tag = _tag(child)
        if tag == "table":
            if inline:
                out.append(inline)
                inline = ""
            if table := _table(child):
                out.append(table)
        elif tag == "list":
            if inline:
                out.append(inline)
                inline = ""
            items = [f"- {_text(i)}" for i in child.findall("v3:item", NS) if _text(i)]
            if items:
                out.append("\n".join(items))
        elif tag == "paragraph":
            if inline:
                out.append(inline)
                inline = ""
            nested = child.find(".//v3:table", NS) is not None or child.find(".//v3:list", NS) is not None
            out += _blocks(child) if nested else ([_text(child)] if _text(child) else [])
        else:  # <content>, <sup>, <linkHtml> … are inline text
            inline = " ".join(filter(None, [inline, _text(child)]))
        tail = " ".join((child.tail or "").split())
        if tail:
            inline = " ".join(filter(None, [inline, tail]))
    if inline:
        out.append(inline)
    return out


def _section(sec, level: int) -> list[str]:
    """A section's own text, then its subsections as deeper headings ("### 2.5 …", "#### Renal Impairment").
    Untitled subsections are part of their parent's text. Highlights excerpts are skipped (they repeat the label)."""
    parts: list[str] = []
    text = sec.find("v3:text", NS)
    if text is not None:
        parts += _blocks(text)
    for child in sec.findall("v3:component/v3:section", NS):
        title = _title(child)
        if title:
            parts.append(f"{'#' * min(level + 1, 4)} {title}")
            parts += _section(child, level + 1)
        else:
            parts += _section(child, level)
    return parts


def label_to_markdown(xml: bytes) -> str:
    """The label sections in KEEP_SECTIONS as Markdown: "## 2 Dosage And Administration", its subsections as
    "### 2.5 Recommended Dosage in Adults with Ulcerative Colitis" (the title says which condition a part is
    about), paragraphs, lists and tables kept as such."""
    root = ET.fromstring(xml)
    parts = []
    body = root.find(".//v3:structuredBody", NS)
    if body is None:
        return ""
    for comp in body.findall("v3:component", NS):
        sec = comp.find("v3:section", NS)
        if sec is None:
            continue
        title = _title(sec)
        if not title or not KEEP_SECTIONS.search(title):
            continue
        parts.append(f"## {title.title()}")
        parts += _section(sec, 2)
    return normalize("\n\n".join(parts))
