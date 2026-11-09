"""Create demo accounts (local development only).

    python scripts/seed_demo.py

Creates a patient, a doctor (assigned to that patient) and an admin (manages the knowledge base).
Passwords are generated and written to .demo_credentials (git-ignored), not printed.
Accounts that already exist are skipped, so the script is safe to re-run.
"""
import secrets
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sqlalchemy import select  # noqa: E402

from medassist.auth import register_admin, register_doctor, register_patient  # noqa: E402
from medassist.db import repository as repo  # noqa: E402
from medassist.db.models import User  # noqa: E402
from medassist.db.session import init_db, session_scope  # noqa: E402

if __name__ == "__main__":
    init_db()
    creds = ROOT / ".demo_credentials"
    lines = []
    with session_scope() as db:
        def exists(email: str) -> bool:
            return db.scalar(select(User).where(User.email == email)) is not None

        if not exists("patient@demo.test"):
            pw = secrets.token_urlsafe(10)
            p = register_patient(db, "patient@demo.test", pw, "Demo Patient", "ar")
            lines.append(f"patient@demo.test  {pw}  ({p.patient_code})")
        if not exists("doctor@demo.test"):
            pw = secrets.token_urlsafe(10)
            d = register_doctor(db, "doctor@demo.test", pw, "Dr. Demo", "Rheumatology")
            patient = db.scalar(select(User).where(User.email == "patient@demo.test")).patient
            repo.assign_patient(db, d, patient)
            lines.append(f"doctor@demo.test   {pw}")
        if not exists("admin@demo.test"):
            pw = secrets.token_urlsafe(10)
            register_admin(db, "admin@demo.test", pw, "KB Admin")
            lines.append(f"admin@demo.test    {pw}")
    if lines:
        with creds.open("a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        print(f"Created {len(lines)} demo account(s); credentials appended to .demo_credentials")
    else:
        print("Demo accounts already exist; see .demo_credentials")
