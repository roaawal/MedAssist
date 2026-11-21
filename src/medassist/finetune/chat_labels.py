"""Labels written by Claude in a chat session, instead of by gpt-4.1-mini through Azure (Phase 5).

The messages already in routing_labels.jsonl / kb_labels.jsonl are exported in small batches; Claude reads a batch
in the chat, applies TRIAGE_PROMPT's rules, and writes an answers file next to it. `apply_answers` then puts those
labels into the label files with the current prompt_sha, so `ft_model_b.py build` uses them like any other label.
No Azure calls and no database are needed.
"""
from __future__ import annotations

import json
from pathlib import Path

from medassist.finetune.routing import clean_label, prompt_sha, read_jsonl, recheck

SOURCE = "claude_chat"


def _write(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def todo(rows: list[dict]) -> list[dict]:
    """Rows still to be labelled in the chat: not yet labelled there with the current triage prompt."""
    sha = prompt_sha()
    return [r for r in rows if not (r.get("label_source") == SOURCE and r.get("prompt_sha") == sha)]


def export_batches(rows: list[dict], out_dir: Path, kind: str, size: int) -> list[Path]:
    """Write the rows still to do as batches of `size`: only what the labeller needs (id, history, text)."""
    left = todo(rows)
    paths = []
    for n, start in enumerate(range(0, len(left), size), 1):
        batch = [{"id": r["id"], **({"history": r["history"]} if r.get("history") else {}), "text": r["text"]}
                 for r in left[start:start + size]]
        path = out_dir / f"{kind}_{n:03d}.jsonl"
        _write(batch, path)
        paths.append(path)
    return paths


def apply_answers(rows: list[dict], answers: list[dict], kind: str) -> tuple[list[dict], dict]:
    """The label rows with the chat's answers put in, and counts. An unusable answer leaves the row unchanged.
    Knowledge-base rows keep their written search query (as label_kb_row does)."""
    by_id = {a.get("id"): a for a in answers}
    out, counts = [], {"applied": 0, "unusable": 0, "unknown_id": len(set(by_id) - {r["id"] for r in rows})}
    sha = prompt_sha()
    for r in rows:
        a = by_id.get(r["id"])
        label = clean_label(a) if a else None
        if a and label is None:
            counts["unusable"] += 1
        if label is None:
            out.append(r)
            continue
        if kind == "kb":
            label["search_query"] = r["label"]["search_query"]
        new = {**r, "label": label, "label_source": SOURCE, "prompt_sha": sha}
        out.append(recheck(new) if kind == "routing" else new)
        counts["applied"] += 1
    return out, counts


def apply_files(label_file: Path, answer_files: list[Path], kind: str) -> dict:
    answers = [a for p in answer_files for a in read_jsonl(p)]
    rows, counts = apply_answers(read_jsonl(label_file), answers, kind)
    _write(rows, label_file)
    counts["still_to_do"] = len(todo(rows))
    return counts
