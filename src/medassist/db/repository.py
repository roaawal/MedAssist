"""Data-access helpers. Keep SQL out of the graphs and the UI."""
from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from medassist.db.models import (
    AuditLog,
    Appointment,
    ChatType,
    Conversation,
    Doctor,
    DoctorAvailability,
    DoctorTimeOff,
    ConsultationNote,
    Prescription,
    DoctorPatientAssignment,
    DoctorReport,
    Document,
    MedicalHistoryEntry,
    Message,
    Patient,
    PatientMemory,
    User,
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


# ---------- Doctor directory and appointments ----------
def search_assigned_patients(s: Session, doctor_id: int, query: str) -> list[Patient]:
    """Search only patients this doctor is authorized to access."""
    from sqlalchemy import or_
    term = (query or "").strip()
    pattern = f"%{term}%" if term else None
    return list(s.scalars(
        select(Patient)
        .join(DoctorPatientAssignment, DoctorPatientAssignment.patient_id == Patient.id)
        .join(Patient.user)
        .where(DoctorPatientAssignment.doctor_id == doctor_id)
        .where(
            or_(Patient.patient_code.ilike(pattern), User.full_name.ilike(pattern), User.email.ilike(pattern))
            if pattern else True
        )
        .order_by(User.full_name.asc())
        .limit(50)
    ))


def list_active_doctors(s: Session) -> list[Doctor]:
    return list(s.scalars(select(Doctor).join(Doctor.user).order_by(User.full_name.asc())))


def get_doctor(s: Session, doctor_id: int) -> Doctor | None:
    return s.get(Doctor, doctor_id)


def doctor_availability_rules(s: Session, doctor_id: int) -> list[DoctorAvailability]:
    return list(s.scalars(
        select(DoctorAvailability).where(
            DoctorAvailability.doctor_id == doctor_id, DoctorAvailability.is_active.is_(True)
        ).order_by(DoctorAvailability.weekday, DoctorAvailability.start_time)
    ))


def add_doctor_availability(s: Session, doctor_id: int, weekday: int, start_time, end_time,
                            slot_minutes: int = 30) -> DoctorAvailability:
    from datetime import datetime
    if weekday not in range(7) or start_time >= end_time:
        raise ValueError("Choose a valid weekday and an end time after the start time.")
    if slot_minutes != 30:
        raise ValueError("Appointment slots are currently fixed at 30 minutes.")
    rule = DoctorAvailability(doctor_id=doctor_id, weekday=weekday, start_time=start_time,
                              end_time=end_time, slot_minutes=slot_minutes)
    s.add(rule)
    s.flush()
    return rule


def remove_doctor_availability(s: Session, doctor_id: int, rule_id: int) -> bool:
    rule = s.scalar(select(DoctorAvailability).where(
        DoctorAvailability.id == rule_id, DoctorAvailability.doctor_id == doctor_id
    ))
    if not rule:
        return False
    s.delete(rule)
    return True


def add_doctor_time_off(s: Session, doctor_id: int, start_date, end_date, reason: str = "Unavailable") -> DoctorTimeOff:
    if end_date < start_date:
        raise ValueError("End date cannot be before start date.")
    item = DoctorTimeOff(doctor_id=doctor_id, start_date=start_date, end_date=end_date,
                         reason=(reason or "Unavailable")[:255])
    s.add(item)
    s.flush()
    return item


def doctor_time_off(s: Session, doctor_id: int, start_date=None, end_date=None) -> list[DoctorTimeOff]:
    stmt = select(DoctorTimeOff).where(DoctorTimeOff.doctor_id == doctor_id)
    if start_date is not None:
        stmt = stmt.where(DoctorTimeOff.end_date >= start_date)
    if end_date is not None:
        stmt = stmt.where(DoctorTimeOff.start_date <= end_date)
    return list(s.scalars(stmt.order_by(DoctorTimeOff.start_date)))


def available_doctor_slots(s: Session, doctor_id: int, day):
    """Return start times in the doctor's configured weekly hours, excluding holidays and bookings."""
    from datetime import datetime, timedelta
    rules = [r for r in doctor_availability_rules(s, doctor_id) if r.weekday == day.weekday()]
    if not rules:
        return []
    if s.scalar(select(DoctorTimeOff.id).where(
        DoctorTimeOff.doctor_id == doctor_id,
        DoctorTimeOff.start_date <= day, DoctorTimeOff.end_date >= day,
    )):
        return []
    slots = []
    now = datetime.now()
    for rule in rules:
        cursor = datetime.combine(day, rule.start_time)
        end = datetime.combine(day, rule.end_time)
        while cursor + timedelta(minutes=rule.slot_minutes) <= end:
            slot_end = cursor + timedelta(minutes=rule.slot_minutes)
            if cursor > now:
                conflict = s.scalar(select(Appointment.id).where(
                    Appointment.doctor_id == doctor_id,
                    Appointment.status.in_(["pending", "confirmed"]),
                    Appointment.scheduled_at < slot_end,
                    Appointment.scheduled_at >= cursor - timedelta(minutes=30),
                ).limit(1))
                if not conflict:
                    slots.append(cursor)
            cursor = slot_end
    return slots


def create_appointment(s: Session, patient_id: int, doctor_id: int, scheduled_at, reason: str) -> Appointment:
    from datetime import timedelta
    # Lock the doctor row on SQL Server while checking and reserving a slot. This
    # serializes simultaneous bookings for the same doctor on supported databases.
    doctor = s.scalar(select(Doctor).where(Doctor.id == doctor_id).with_for_update())
    if not doctor:
        raise ValueError("The selected doctor is not available.")
    allowed_slots = available_doctor_slots(s, doctor_id, scheduled_at.date())
    if scheduled_at not in allowed_slots:
        raise ValueError("That time is not available. Please choose one of the doctor's open slots.")
    appointment = Appointment(
        patient_id=patient_id, doctor_id=doctor_id, scheduled_at=scheduled_at,
        reason=(reason or "")[:1000], status="pending",
    )
    s.add(appointment)
    s.flush()
    patient = s.get(Patient, patient_id)
    if patient:
        assign_patient(s, doctor, patient)
    return appointment


def add_consultation_note(s: Session, doctor_id: int, patient_id: int, note: str,
                          diagnosis: str = "", appointment_id: int | None = None) -> ConsultationNote:
    if not s.scalar(select(DoctorPatientAssignment.id).where(
        DoctorPatientAssignment.doctor_id == doctor_id,
        DoctorPatientAssignment.patient_id == patient_id,
    )):
        raise PermissionError("This patient is not assigned to this doctor.")
    item = ConsultationNote(patient_id=patient_id, doctor_id=doctor_id,
                            appointment_id=appointment_id, diagnosis=(diagnosis or "")[:1000], note=note)
    s.add(item)
    s.flush()
    return item


def list_consultation_notes(s: Session, doctor_id: int, patient_id: int) -> list[ConsultationNote]:
    return list(s.scalars(select(ConsultationNote).where(
        ConsultationNote.doctor_id == doctor_id, ConsultationNote.patient_id == patient_id
    ).order_by(ConsultationNote.created_at.desc())))


def add_prescription(s: Session, doctor_id: int, patient_id: int, medication_name: str, dose: str,
                     frequency: str, duration: str, instructions: str = "",
                     appointment_id: int | None = None) -> Prescription:
    if not s.scalar(select(DoctorPatientAssignment.id).where(
        DoctorPatientAssignment.doctor_id == doctor_id,
        DoctorPatientAssignment.patient_id == patient_id,
    )):
        raise PermissionError("This patient is not assigned to this doctor.")
    item = Prescription(patient_id=patient_id, doctor_id=doctor_id, appointment_id=appointment_id,
                        medication_name=medication_name[:255], dose=dose[:128],
                        frequency=frequency[:128], duration=duration[:128],
                        instructions=instructions or "")
    s.add(item)
    s.flush()
    return item


def list_prescriptions(s: Session, doctor_id: int, patient_id: int) -> list[Prescription]:
    return list(s.scalars(select(Prescription).where(
        Prescription.doctor_id == doctor_id, Prescription.patient_id == patient_id
    ).order_by(Prescription.created_at.desc())))

def doctor_appointments(s: Session, doctor_id: int, statuses: list[str] | None = None) -> list[Appointment]:
    stmt = select(Appointment).where(Appointment.doctor_id == doctor_id)
    if statuses:
        stmt = stmt.where(Appointment.status.in_(statuses))
    return list(s.scalars(stmt.order_by(Appointment.scheduled_at.asc())))


def patient_appointments(s: Session, patient_id: int) -> list[Appointment]:
    return list(s.scalars(
        select(Appointment).where(Appointment.patient_id == patient_id)
        .order_by(Appointment.scheduled_at.desc())
    ))


def update_appointment_status(s: Session, appointment_id: int, doctor_id: int, status: str) -> bool:
    allowed = {"confirmed", "completed", "cancelled"}
    if status not in allowed:
        raise ValueError("Invalid appointment status")
    appointment = s.scalar(select(Appointment).where(
        Appointment.id == appointment_id, Appointment.doctor_id == doctor_id
    ))
    if not appointment:
        return False

    appointment.status = status

    # Grant the doctor access to this patient only after the doctor confirms
    # the appointment. assign_patient() is idempotent, so confirming again
    # cannot create duplicate access grants.
    if status == "confirmed":
        doctor = s.get(Doctor, doctor_id)
        patient = s.get(Patient, appointment.patient_id)
        if not doctor or not patient:
            raise ValueError("Cannot confirm appointment: doctor or patient record was not found.")
        assign_patient(s, doctor, patient)

    return True


def doctor_patient_overview(s: Session, patient_id: int) -> dict:
    """Return a concise clinical overview; caller must authorize before calling."""
    patient = get_patient(s, patient_id)
    if not patient:
        return {}
    return {
        "profile": patient_profile_dict(patient),
        "history": list_history(s, patient_id),
        "documents": list_documents(s, patient_id),
        "reports": list_reports(s, patient_id),
        "conversations": list_conversations(s, patient_id, ChatType.general)
                        + list_conversations(s, patient_id, ChatType.ra),
        "appointments": patient_appointments(s, patient_id),
    }
