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


def label_to_markdown(xml: bytes) -> str:
    root = ET.fromstring(xml)
    parts = []
    body = root.find(".//v3:structuredBody", NS)
    if body is None:
        return ""
    for comp in body.findall("v3:component", NS):
        sec = comp.find("v3:section", NS)
        if sec is None:
            continue
        t = sec.find("v3:title", NS)
        title = " ".join("".join(t.itertext()).split()) if t is not None else ""
        if not title or not KEEP_SECTIONS.search(title):
            continue
        text = " ".join(" ".join(sec.itertext()).split())
        if text.lower().startswith(title.lower()):
            text = text[len(title):].strip()
        parts.append(f"## {title.title()}\n\n{text}")
    return normalize("\n\n".join(parts))
