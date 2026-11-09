"""Create all tables.  python scripts/init_db.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medassist.db.session import init_db  # noqa: E402

if __name__ == "__main__":
    init_db()
    print("Database initialised.")
