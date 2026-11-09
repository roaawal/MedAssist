"""Embed curated knowledge into the vector store.

    python scripts/ingest.py general
    python scripts/ingest.py ra
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medassist.rag.ingest import ingest  # noqa: E402

if __name__ == "__main__":
    kbs = sys.argv[1:] or ["general", "ra"]
    for kb in kbs:
        if kb not in ("general", "ra"):
            sys.exit(f"Unknown KB: {kb}")
        print(f"{kb}: {ingest(kb)} chunks indexed")
