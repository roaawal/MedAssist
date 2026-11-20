"""Model B's training file (Phase 5): one chat example per message, in the Hugging Face TRL `messages` format.

Each example is exactly what the app's triage step sends (`graphs.chat.triage_messages`: the triage prompt, term
hints, earlier turns, the patient's message) followed by the answer Model B must write: one JSON object
{"route", "ra_cues", "search_query", "summary"}. So Model B is trained on the same input it will get in the app.

Two sources:
- routing rows (routing_labels.jsonl): generated patient messages and conversations, labelled by the triage prompt.
  Only rows that agree with their situation are used; the rest wait for a person to decide.
- knowledge-base rows (query_pairs.jsonl): patient questions written from the RA knowledge base, each with the
  ideal English search query for its chunk. They have no route yet, so `label_kb` sends each through the same
  triage prompt for the route, cues and summary, and keeps the ideal search query.

Dev split: knowledge-base rows keep their split (by chunk, as for Model A); a routing message goes to dev by a hash
of its id, with all its languages together. The routing TEST set (data/eval/routing.jsonl) was already kept out
when the messages were made.
"""
from __future__ import annotations

import hashlib
import json
import logging
from collections import Counter
from pathlib import Path
from typing import Callable

from medassist.finetune.routing import clean_label, prompt_sha, read_jsonl

log = logging.getLogger(__name__)

DEV_SHARE = 10  # percent of routing messages held out for dev
_ROLES = {"system": "system", "human": "user", "ai": "assistant"}


def kb_id(row: dict) -> str:
    return hashlib.sha256(f"{row['chunk_id']}|{row['lang']}|{row['question']}".encode("utf-8")).hexdigest()[:16]


def _never_trained_as_non_emergency(text: str, route: str) -> bool:
    """False when the app's fixed emergency phrases fire but the label is not an emergency: such a row is left
    out, so Model B is never taught that a fixed-phrase emergency is something else."""
    from medassist.safety import screen_emergency

    return route == "emergency" or not screen_emergency(text).is_emergency


def label_kb_row(model, row: dict) -> dict | None:
    """The triage decision for one knowledge-base question, with the ideal search query kept. None if unusable."""
    from medassist.graphs.chat import _content_filtered, _parse_triage, triage_messages

    msgs, _ = triage_messages(row["question"], [], [])
    try:
        label, source = clean_label(_parse_triage(str(model.invoke(msgs).content))), "model"
    except Exception as exc:
        if not _content_filtered(exc):
            raise
        label, source = {"route": "emergency", "ra_cues": [], "search_query": "", "summary": ""}, "content_filter"
    if label is None:
        return None
    label["search_query"] = row["search_query"]  # written for this chunk: the search that finds it
    return {"id": kb_id(row), "lang": row["lang"], "split": row["split"], "source_code": row.get("source_code"),
            "text": row["question"], "label": label, "label_source": source, "prompt_sha": prompt_sha()}


def run_kb_labels(model, rows: list[dict], path: Path, on_progress: Callable[[int, int], None] | None = None) -> int:
    """Label every knowledge-base question not yet in `path` (resumes). Labels from an older triage prompt are moved
    to a .bak file and made again. Returns how many were written."""
    have = read_jsonl(path)
    current = [r for r in have if r.get("prompt_sha") == prompt_sha()]
    if len(current) < len(have):
        old = path.with_name(f"{path.stem}.{have[0].get('prompt_sha') or 'old'}.bak.jsonl")
        old.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in have if r not in current),
                       encoding="utf-8")
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in current), encoding="utf-8")
        log.warning("Removed %d labels made with an older triage prompt; labelling them again", len(have) - len(current))
    done = {r["id"] for r in current}
    todo = [r for r in rows if kb_id(r) not in done]
    path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with path.open("a", encoding="utf-8") as f:
        for i, row in enumerate(todo, 1):
            try:
                out = label_kb_row(model, row)
            except Exception as exc:
                log.warning("Labelling failed for %s: %s", kb_id(row), exc)
                out = None
            if out:
                f.write(json.dumps(out, ensure_ascii=False) + "\n")
                f.flush()
                written += 1
            if on_progress:
                on_progress(i, len(todo))
    return written


def to_example(text: str, history: list[dict], label: dict, short: bool = False) -> dict:
    """One training example: the app's triage input (full rules, or Model B's short instructions), then the answer."""
    from medassist.graphs.chat import triage_messages

    msgs, _ = triage_messages(text, history, [], short=short)
    answer = {k: label[k] for k in ("route", "ra_cues", "search_query", "summary")}
    return {"messages": [*({"role": _ROLES[m.type], "content": str(m.content)} for m in msgs),
                         {"role": "assistant", "content": json.dumps(answer, ensure_ascii=False)}]}


def is_dev_message(item_id: str) -> bool:
    return int(hashlib.sha256(item_id.encode("utf-8")).hexdigest()[:8], 16) % 100 < DEV_SHARE


def build(routing_rows: list[dict], kb_rows: list[dict], short: bool = False,
          repeat_routing: int = 1) -> tuple[list[dict], list[dict], dict]:
    """(train examples, dev examples, counts). Each example also records where it came from.
    repeat_routing: each patient message appears this many times in TRAIN (not dev), so the 1,970 patient messages
    are not outweighed by the 6,700 knowledge-base questions."""
    sha = prompt_sha()
    train, dev, left_out = [], [], Counter()
    for r in routing_rows:
        if r.get("prompt_sha") != sha:
            left_out["routing: older prompt"] += 1
        elif not r["agree"]:
            left_out["routing: disagrees with its situation"] += 1
        elif not _never_trained_as_non_emergency(r["text"], r["label"]["route"]):
            left_out["routing: fixed emergency phrase, not labelled emergency"] += 1
        else:
            ex = {**to_example(r["text"], r["history"], r["label"], short), "kind": "routing", "lang": r["lang"],
                  "route": r["label"]["route"]}
            if is_dev_message(r["item_id"]):
                dev.append(ex)
            else:
                train.extend([ex] * repeat_routing)
    for r in kb_rows:
        if r.get("prompt_sha") != sha:
            left_out["knowledge base: older prompt"] += 1
        elif r.get("label_source") == "content_filter":  # Azure blocked an ordinary medicine question: no real label
            left_out["knowledge base: blocked by Azure's content filter"] += 1
        elif not _never_trained_as_non_emergency(r["text"], r["label"]["route"]):
            left_out["knowledge base: fixed emergency phrase, not labelled emergency"] += 1
        else:
            ex = {**to_example(r["text"], [], r["label"], short), "kind": "kb", "lang": r["lang"],
                  "route": r["label"]["route"]}
            (dev if r["split"] == "dev" else train).append(ex)
    counts = {"train": len(train), "dev": len(dev), "left_out": left_out,
              "train_by_kind": Counter(e["kind"] for e in train), "train_routes": Counter(e["route"] for e in train),
              "train_langs": Counter(e["lang"] for e in train)}
    return train, dev, counts


def test_examples(items: list[dict], short: bool = False) -> list[dict]:
    """The routing test set (data/eval/routing.jsonl) in the training-file format, so the Kaggle script can run
    Model B on it. The final assistant message holds only the expected route; it is never shown to the model."""
    out = []
    for item in items:
        label = {"route": item["route"], "ra_cues": [], "search_query": "", "summary": ""}
        ex = to_example(item["text"], item.get("history", []), label, short)
        out.append({**ex, "id": item["id"], "lang": item["lang"], "route": item["route"],
                    "also_ok": item.get("also_ok", [])})
    return out


def model_b_route(reply: str) -> str:
    """The route in one Model B reply, or "" if it has none the app could use (the app then uses its keyword
    fallback)."""
    from medassist.graphs.prompts import ROUTES

    start, end = reply.find("{"), reply.rfind("}")
    try:
        route = json.loads(reply[start:end + 1]).get("route")
    except (ValueError, AttributeError):
        route = None
    return route if route in ROUTES else ""


def write_jsonl(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
