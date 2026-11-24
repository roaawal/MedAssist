"""Create a doctor login in the configured MedAssist database.

Run: python scripts/create_doctor.py
Use only from a trusted administrator workstation / deployment environment.
"""
import getpass
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from medassist.auth import register_doctor  # noqa: E402
from medassist.db.session import init_db, session_scope  # noqa: E402


def main() -> None:
    init_db()
    name = input("Doctor full name: ").strip()
    email = input("Doctor email: ").strip().lower()
    specialty = input("Specialty: ").strip()
    license_number = input("License number (optional): ").strip() or None
    password = getpass.getpass("Temporary password (minimum 8 characters): ")
    if not name or "@" not in email or not specialty or len(password) < 8:
        raise SystemExit("Name, valid email, specialty and password (8+ characters) are required.")
    with session_scope() as db:
        doctor = register_doctor(db, email, password, name, specialty)
        doctor.license_number = license_number
        print(f"Created doctor account: {email} (doctor_id={doctor.id})")


if __name__ == "__main__":
    main()
