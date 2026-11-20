"""Fine-tuning data and training (Phase 5 of docs/PLAN.md)."""
from pathlib import Path

FT_DIR = Path(__file__).resolve().parents[3] / "data" / "finetuning"
QUESTIONS_FILE = FT_DIR / "train_questions.jsonl"   # 3 questions per chunk, each in 3 languages
PAIRS_FILE = FT_DIR / "embedding_pairs.jsonl"       # Model A: (question, chunk, hard negatives)
QUERIES_FILE = FT_DIR / "query_pairs.jsonl"         # Model B: (question -> English search query)
ROUTING_MESSAGES_FILE = FT_DIR / "routing_messages.jsonl"  # Model B: generated patient messages, 3 languages
ROUTING_LABELS_FILE = FT_DIR / "routing_labels.jsonl"      # Model B: the triage model's decision for each one
KB_LABELS_FILE = FT_DIR / "kb_labels.jsonl"                # Model B: triage decision for each knowledge-base question
MODEL_B_TRAIN_FILE = FT_DIR / "model_b_train.jsonl"        # Model B: final training examples (TRL messages format)
MODEL_B_DEV_FILE = FT_DIR / "model_b_dev.jsonl"            # Model B: held-out examples to pick the checkpoint
