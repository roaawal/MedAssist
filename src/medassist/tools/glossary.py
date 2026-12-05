"""Bilingual medical glossary (data/glossary.json)."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from medassist.config import PROJECT_ROOT

GLOSSARY_FILE = PROJECT_ROOT / "data" / "glossary.json"


@lru_cache
def load_glossary(path: Path = GLOSSARY_FILE) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
