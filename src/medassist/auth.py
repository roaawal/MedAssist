"""Authentication and authorization.

Prototype: stdlib PBKDF2 password hashing + role checks.
Azure target: replace `authenticate` with Microsoft Entra ID (MSAL) and keep
`can_access_patient` as the single authorization choke point.
"""
from __future__ import annotations

import hashlib
import hmac
import secrets
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from medassist.db.models import Doctor, DoctorPatientAssignment, Patient, Role, User

_ITERATIONS = 310_000


def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), _ITERATIONS).hex()
    return f"pbkdf2_sha256${_ITERATIONS}${salt}${digest}"


def verify_password(password: str, stored: str) -> bool:
    try:
        _, iterations, salt, digest = stored.split("$")
    except ValueError:
        return False
    candidate = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), int(iterations)).hex()
    return hmac.compare_digest(candidate, digest)


@dataclass(frozen=True)
class CurrentUser:
    user_id: int
    full_name: str
    role: Role
    language: str
    patient_id: int | None = None
    doctor_id: int | None = None


def authenticate(s: Session, email: str, password: str) -> CurrentUser | None:
    user = s.scalar(select(User).where(User.email == email.strip().lower()))
    if not user or not verify_password(password, user.password_hash):
        return None
    return CurrentUser(
        user_id=user.id,
        full_name=user.full_name,
        role=user.role,
        language=user.preferred_language,
        patient_id=user.patient.id if user.patient else None,
        doctor_id=user.doctor.id if user.doctor else None,
    )


def register_patient(s: Session, email: str, password: str, full_name: str, language: str = "en") -> Patient:
    email = email.strip().lower()
    if s.scalar(select(User).where(User.email == email)):
        raise ValueError("Email already registered")
    user = User(email=email, password_hash=hash_password(password), full_name=full_name, role=Role.patient,
                preferred_language=language)
    patient = Patient(user=user)
    s.add_all([user, patient])
    s.flush()
    return patient


def register_doctor(s: Session, email: str, password: str, full_name: str, specialty: str) -> Doctor:
    email = email.strip().lower()
    if s.scalar(select(User).where(User.email == email)):
        raise ValueError("Email already registered")
    user = User(email=email, password_hash=hash_password(password), full_name=full_name, role=Role.doctor)
    doctor = Doctor(user=user, specialty=specialty)
    s.add_all([user, doctor])
    s.flush()
    return doctor


def register_admin(s: Session, email: str, password: str, full_name: str) -> User:
    email = email.strip().lower()
    if s.scalar(select(User).where(User.email == email)):
        raise ValueError("Email already registered")
    user = User(email=email, password_hash=hash_password(password), full_name=full_name, role=Role.admin)
    s.add(user)
    s.flush()
    return user


def can_access_patient(s: Session, user: CurrentUser, patient_id: int) -> bool:
    """Single authorization rule for patient data."""
    if user.role == Role.admin:
        return True
    if user.role == Role.patient:
        return user.patient_id == patient_id
    if user.role == Role.doctor and user.doctor_id is not None:
        return (
            s.scalar(
                select(DoctorPatientAssignment.id).where(
                    DoctorPatientAssignment.doctor_id == user.doctor_id,
                    DoctorPatientAssignment.patient_id == patient_id,
                )
            )
            is not None
        )
    return False
