"""Cut a Markdown page into chunks for the search index (shared by kb/index.py and rag/ingest.py).

- Sections follow the headings. A drug label's chunk is introduced by its full heading path
  ("2 Dosage And Administration › 2.5 Recommended Dosage in Adults with Ulcerative Colitis"): those headings are
  built from DailyMed's structured label (kb/dailymed.py), so their levels are right. Web pages use heading levels
  loosely (a site's "Complications" sits one level under "Risk factors", a table title is a top heading), so their
  chunks keep only their own heading, and any small neighbouring sections may merge.
- Small sibling sections are merged up to the size limit (a lab-test page's short "What is it used for?",
  "Why do I need it?" … become one chunk instead of several fragments), each keeping its heading in bold.
- Tables are kept whole when they fit; a bigger table is split by rows and every part repeats the caption and the
  header row, so "| Moderate RI | 5 mg once daily |" never stands without its columns.
- Reference lists are left out (they match many searches and say nothing a patient needs).
- Drug-label chunks under a heading that names a condition or patient group carry that condition
  (kb/conditions.py).
- "<!-- page N -->" markers (PDFs read page by page) give each chunk its page and are then removed, like any other
  HTML comment.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from langchain_text_splitters import RecursiveCharacterTextSplitter

from medassist.kb.conditions import conditions_in

CHUNK_SIZE = 1200
_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE, chunk_overlap=150, separators=["\n\n", "\n", ". ", "۔ ", "، ", " ", ""]
)
_HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
_SKIP = re.compile(r"^\W*(references?|bibliography|citations?|works cited|sources|footnotes|further reading)\W*$",
                   re.IGNORECASE)
_CAPTION = re.compile(r"^(table|جدول)\s*\d+", re.IGNORECASE)
_PAGE = re.compile(r"<!--\s*page\s+(\d+)\s*-->", re.IGNORECASE)
_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
TAGGED_DOC_TYPES = ("drug_label", "drug_info")
NESTED_DOC_TYPES = ("drug_label",)  # heading levels we produce ourselves, so a heading path can be trusted


@dataclass
class Piece:
    text: str
    path: list[str] = field(default_factory=list)  # heading path of the (first) section in the chunk
    headings: list[str] = field(default_factory=list)  # every section merged into the chunk
    conditions: list[str] = field(default_factory=list)
    page: int | None = None

    @property
    def heading(self) -> str:
        return " › ".join(self.path)

    @property
    def section(self) -> str:
        """For the index's "section" field: the heading path, plus the other sections merged in."""
        return "; ".join([self.heading, *self.headings[1:]]) if len(self.headings) > 1 else self.heading


def sections(markdown: str) -> list[tuple[list[str], str]]:
    """[(heading path, body)] in page order. Text before the first heading has the path []."""
    out: list[tuple[list[str], str]] = []
    stack: list[tuple[int, str]] = []
    buf: list[str] = []

    def flush():
        body = "\n".join(buf).strip()
        if body:
            out.append(([h for _, h in stack], body))
        buf.clear()

    for line in markdown.splitlines():
        m = _HEADING.match(line)
        if m:
            flush()
            level = len(m.group(1))
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, m.group(2).strip()))
        else:
            buf.append(line)
    flush()
    return out


def _is_table(block: str) -> bool:
    lines = [ln for ln in block.splitlines() if ln.strip()]
    return len(lines) >= 2 and lines[-1].lstrip().startswith("|") and any(
        ln.lstrip().startswith("|") for ln in lines[:2] + lines[-1:])


def _split_table(block: str, size: int) -> list[str]:
    lines = block.splitlines()
    first = next(i for i, ln in enumerate(lines) if ln.lstrip().startswith("|"))
    caption = "\n".join(lines[:first]).strip()
    rows = lines[first:]
    has_rule = len(rows) > 1 and re.match(r"^\s*\|[\s:|-]+\|\s*$", rows[1])
    header = rows[:2] if has_rule else rows[:1]
    head = ([caption, ""] if caption else []) + header
    parts, cur = [], list(head)
    for row in rows[len(header):]:
        if len(cur) > len(head) and len("\n".join(cur + [row])) > size:
            parts.append("\n".join(cur))
            cur = list(head)
        cur.append(row)
    if len(cur) > len(head):
        parts.append("\n".join(cur))
    return parts


def _units(body: str, size: int) -> list[str]:
    """Paragraphs, tables (whole, or split by rows) and pieces of over-long paragraphs."""
    blocks = [b.strip() for b in re.split(r"\n\s*\n", body) if b.strip()]
    merged: list[str] = []
    for b in blocks:  # a "Table 3: …" caption belongs to the table under it
        if merged and _is_table(b) and _CAPTION.match(merged[-1]) and "\n" not in merged[-1]:
            merged[-1] = f"{merged[-1]}\n\n{b}"
        else:
            merged.append(b)
    out: list[str] = []
    for b in merged:
        if len(b) <= size:
            out.append(b)
        elif _is_table(b):
            out += _split_table(b, size)
        else:
            out += _splitter.split_text(b)
    return out


def _pack(units: list[str], size: int) -> list[str]:
    out: list[str] = []
    for u in units:
        if out and len(out[-1]) + 2 + len(u) <= size:
            out[-1] = f"{out[-1]}\n\n{u}"
        else:
            out.append(u)
    return out


def chunk_markdown(markdown: str, doc_type: str = "", size: int = CHUNK_SIZE, nested: bool | None = None) -> list[Piece]:
    """`nested`: keep the whole heading path (default: drug labels only, see the module note)."""
    tag = doc_type in TAGGED_DOC_TYPES
    nested = doc_type in NESTED_DOC_TYPES if nested is None else nested
    pieces: list[Piece] = []
    group: Piece | None = None  # small sibling sections being merged

    def close():
        nonlocal group
        if group is not None:
            pieces.append(group)
            group = None

    for path, body in sections(markdown):
        if path and _SKIP.match(path[-1]) if not nested else any(_SKIP.match(h) for h in path):
            continue
        if not nested:
            path = path[-1:]
        conds = conditions_in(*path) if tag else []
        if len(body) <= size:
            extra = f"\n\n**{path[-1]}**\n\n{body}" if path else f"\n\n{body}"
            if (group is not None and group.path[:-1] == path[:-1] and group.conditions == conds
                    and len(group.text) + len(extra) <= size):
                group.text += extra
                group.headings.append(path[-1] if path else "")
                continue
            close()
            group = Piece(body, list(path), [path[-1] if path else ""], conds)
            continue
        close()
        for text in _pack(_units(body, size), size):
            pieces.append(Piece(text, list(path), [path[-1] if path else ""], conds))
    close()

    page = None  # pages from "<!-- page N -->" markers, in page order
    out = []
    for p in pieces:
        lead = _PAGE.match(p.text.lstrip())
        p.page = int(lead.group(1)) if lead else page
        marks = _PAGE.findall(p.text)
        page = int(marks[-1]) if marks else page
        p.text = re.sub(r"\n{3,}", "\n\n", _COMMENT.sub("", p.text)).strip()
        if p.text:
            out.append(p)
    return out
