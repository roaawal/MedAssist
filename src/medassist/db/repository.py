"""Data-access helpers. Keep SQL out of the graphs and the UI."""
from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from medassist.db.models import (
    AuditLog,
    ChatType,
    Conversation,
    Doctor,
    DoctorPatientAssignment,
    DoctorReport,
    Document,
    MedicalHistoryEntry,
    Message,
    Patient,
    PatientMemory,
)


# ---------- Patients ----------
def get_patient(s: Session, patient_id: int) -> Patient | None:
    return s.get(Patient, patient_id)


def get_patient_by_code(s: Session, code: str) -> Patient | None:
    return s.scalar(select(Patient).where(Patient.patient_code == code))


def patient_profile_dict(p: Patient) -> dict:
    return {
        "patient_code": p.patient_code,
        "name": p.user.full_name,
        "date_of_birth": p.date_of_birth.isoformat() if p.date_of_birth else None,
        "sex": p.sex,
        "city": p.city,
        "allergies": p.allergies or [],
        "chronic_conditions": p.chronic_conditions or [],
        "current_medications": p.current_medications or [],
    }


def list_history(s: Session, patient_id: int) -> list[MedicalHistoryEntry]:
    return list(
        s.scalars(
            select(MedicalHistoryEntry)
            .where(MedicalHistoryEntry.patient_id == patient_id)
            .order_by(MedicalHistoryEntry.created_at.desc())
        )
    )


def add_history(s: Session, patient_id: int, category: str, description: str, source: str = "patient") -> MedicalHistoryEntry:
    entry = MedicalHistoryEntry(patient_id=patient_id, category=category, description=description, source=source)
    s.add(entry)
    s.flush()
    return entry


# ---------- Memory ----------
def recent_memories(s: Session, patient_id: int, limit: int) -> list[PatientMemory]:
    return list(
        s.scalars(
            select(PatientMemory)
            .where(PatientMemory.patient_id == patient_id)
            .order_by(PatientMemory.created_at.desc())
            .limit(limit)
        )
    )


def add_memories(s: Session, patient_id: int, facts: list[dict], conversation_id: int | None) -> None:
    existing = {m.fact.strip().lower() for m in recent_memories(s, patient_id, 500)}
    for f in facts:
        text = (f.get("fact") or "").strip()
        if text and text.lower() not in existing:
            s.add(
                PatientMemory(
                    patient_id=patient_id,
                    fact=text,
                    category=f.get("category", "general"),
                    source_conversation_id=conversation_id,
                )
            )
            existing.add(text.lower())


# ---------- Conversations ----------
def create_conversation(s: Session, patient_id: int, chat_type: ChatType, title: str = "New consultation") -> Conversation:
    conv = Conversation(patient_id=patient_id, chat_type=chat_type, title=title)
    s.add(conv)
    s.flush()
    return conv


def list_conversations(s: Session, patient_id: int, chat_type: ChatType) -> list[Conversation]:
    return list(
        s.scalars(
            select(Conversation)
            .where(Conversation.patient_id == patient_id, Conversation.chat_type == chat_type)
            .order_by(Conversation.created_at.desc())
        )
    )


def recent_messages(s: Session, conversation_id: int, limit: int) -> list[Message]:
    rows = list(
        s.scalars(
            select(Message).where(Message.conversation_id == conversation_id).order_by(Message.id.desc()).limit(limit)
        )
    )
    return list(reversed(rows))


def add_message(s: Session, conversation_id: int, role: str, content: str, **kw) -> Message:
    msg = Message(conversation_id=conversation_id, role=role, content=content, **kw)
    s.add(msg)
    s.flush()
    return msg


# ---------- Documents & reports ----------
def list_documents(s: Session, patient_id: int) -> list[Document]:
    return list(
        s.scalars(select(Document).where(Document.patient_id == patient_id).order_by(Document.uploaded_at.desc()))
    )


def list_reports(s: Session, patient_id: int) -> list[DoctorReport]:
    return list(
        s.scalars(
            select(DoctorReport).where(DoctorReport.patient_id == patient_id).order_by(DoctorReport.created_at.desc())
        )
    )


# ---------- Doctors ----------
def assigned_patients(s: Session, doctor_id: int) -> list[Patient]:
    return list(
        s.scalars(
            select(Patient)
            .join(DoctorPatientAssignment, DoctorPatientAssignment.patient_id == Patient.id)
            .where(DoctorPatientAssignment.doctor_id == doctor_id)
        )
    )


def assign_patient(s: Session, doctor: Doctor, patient: Patient) -> None:
    exists = s.scalar(
        select(DoctorPatientAssignment).where(
            DoctorPatientAssignment.doctor_id == doctor.id, DoctorPatientAssignment.patient_id == patient.id
        )
    )
    if not exists:
        s.add(DoctorPatientAssignment(doctor_id=doctor.id, patient_id=patient.id))


def audit(s: Session, actor_user_id: int, action: str, patient_id: int | None = None, detail: str | None = None) -> None:
    s.add(AuditLog(actor_user_id=actor_user_id, patient_id=patient_id, action=action, detail=detail))
