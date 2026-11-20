"""Evaluation set and scoring (Phase 2 of docs/PLAN.md)."""
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parents[3] / "data" / "eval"
ROUTING_FILE = EVAL_DIR / "routing.jsonl"
QUESTIONS_FILE = EVAL_DIR / "retrieval.jsonl"
RESULTS_DIR = EVAL_DIR / "results"
LANGS = ("en", "ar", "ar_eg")
