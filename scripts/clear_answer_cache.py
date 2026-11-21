"""Remove every saved answer from the answer cache (all patients).  python scripts/clear_answer_cache.py

Use it after testing gave bad answers, or after a knowledge-base or prompt update, so old answers are not reused.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medassist import answer_cache  # noqa: E402

if __name__ == "__main__":
    print(f"Removed {answer_cache.clear()} saved answers.")
