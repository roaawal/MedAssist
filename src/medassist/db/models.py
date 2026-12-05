"""Relational data model (Azure SQL or PostgreSQL in prod, SQLite for local dev/tests).

Text columns are Unicode / UnicodeText: NVARCHAR on SQL Server, so Arabic is stored correctly; on PostgreSQL and
SQLite they are the same VARCHAR / TEXT as before. URL and hash columns stay String (VARCHAR) because they are
indexed and SQL Server limits an index key to 1700 bytes."""
from __future__ import annotations

import enum
import secrets
from datetime import date, datetime, time, timezone

from sqlalchemy import (
    JSON,
    Date,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Integer,
    String,
    Time,
    Unicode,
    UnicodeText,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def new_patient_code() -> str:
    return f"PT-{secrets.token_hex(4).upper()}"


class Base(DeclarativeBase):
    pass


class Role(str, enum.Enum):
    patient = "patient"
    doctor = "doctor"
    admin = "admin"


class ChatType(str, enum.Enum):
    general = "general"
    ra = "ra"
    lung = "lung"  # lung cancer specialist


class DocumentKind(str, enum.Enum):
    lab_report = "lab_report"
    radiology_report = "radiology_report"  # written report of an X-ray, MRI or ultrasound
    scan_image = "scan_image"              # the picture itself (photo, PNG, DICOM): stored, never read by AI
    medical_document = "medical_document"
    xray = "xray"
    mri = "mri"
    ultrasound = "ultrasound"
    other = "other"


class ProcessingStatus(str, enum.Enum):
    uploaded = "uploaded"
    text_extracted = "text_extracted"
    analyzed = "analyzed"
    failed = "failed"


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(primary_key=True)
    email: Mapped[str] = mapped_column(Unicode(255), unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(Unicode(255))
    full_name: Mapped[str] = mapped_column(Unicode(255))
    role: Mapped[Role] = mapped_column(Enum(Role))
    preferred_language: Mapped[str] = mapped_column(Unicode(8), default="en")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    patient: Mapped["Patient | None"] = relationship(back_populates="user", uselist=False)
    doctor: Mapped["Doctor | None"] = relationship(back_populates="user", uselist=False)


class Patient(Base):
    __tablename__ = "patients"

    id: Mapped[int] = mapped_column(primary_key=True)
    patient_code: Mapped[str] = mapped_column(Unicode(16), unique=True, index=True, default=new_patient_code)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), unique=True)
    date_of_birth: Mapped[date | None] = mapped_column(Date)
    sex: Mapped[str | None] = mapped_column(Unicode(16))
    city: Mapped[str | None] = mapped_column(Unicode(128))
    allergies: Mapped[list] = mapped_column(JSON, default=list)
    chronic_conditions: Mapped[list] = mapped_column(JSON, default=list)
    current_medications: Mapped[list] = mapped_column(JSON, default=list)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    user: Mapped[User] = relationship(back_populates="patient")
    history: Mapped[list["MedicalHistoryEntry"]] = relationship(back_populates="patient", cascade="all, delete-orphan")
    memories: Mapped[list["PatientMemory"]] = relationship(back_populates="patient", cascade="all, delete-orphan")
    conversations: Mapped[list["Conversation"]] = relationship(back_populates="patient", cascade="all, delete-orphan")
    documents: Mapped[list["Document"]] = relationship(back_populates="patient", cascade="all, delete-orphan")
    reports: Mapped[list["DoctorReport"]] = relationship(back_populates="patient", cascade="all, delete-orphan")


class Doctor(Base):
    __tablename__ = "doctors"

    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), unique=True)
    specialty: Mapped[str] = mapped_column(Unicode(128), default="General Practice")
    license_number: Mapped[str | None] = mapped_column(Unicode(64))

    user: Mapped[User] = relationship(back_populates="doctor")


class Appointment(Base):
    """A patient booking assigned to one doctor."""
    __tablename__ = "appointments"

    id: Mapped[int] = mapped_column(primary_key=True)
    patient_id: Mapped[int] = mapped_column(ForeignKey("patients.id"), index=True)
    doctor_id: Mapped[int] = mapped_column(ForeignKey("doctors.id"), index=True)
    scheduled_at: Mapped[datetime] = mapped_column(DateTime(timezone=False), index=True)  # clinic local time
    reason: Mapped[str] = mapped_column(Unicode(1000), default="")
    status: Mapped[str] = mapped_column(String(24), default="pending", index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)


class DoctorAvailability(Base):
    """Recurring weekly working-hours rule for a doctor (weekday: Monday=0)."""
    __tablename__ = "doctor_availability"
    __table_args__ = (UniqueConstraint("doctor_id", "weekday", "start_time", "end_time"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    doctor_id: Mapped[int] = mapped_column(ForeignKey("doctors.id"), index=True)
    weekday: Mapped[int] = mapped_column(Integer)  # Monday=0 ... Sunday=6
    start_time: Mapped[time] = mapped_column(Time)
    end_time: Mapped[time] = mapped_column(Time)
    slot_minutes: Mapped[int] = mapped_column(Integer, default=30)
    is_active: Mapped[bool] = mapped_column(default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class DoctorTimeOff(Base):
    """Doctor holiday or unavailable period; dates are inclusive, local clinic dates."""
    __tablename__ = "doctor_time_off"

    id: Mapped[int] = mapped_column(primary_key=True)
    doctor_id: Mapped[int] = mapped_column(ForeignKey("doctors.id"), index=True)
    start_date: Mapped[date] = mapped_column(Date)
    end_date: Mapped[date] = mapped_column(Date)
    reason: Mapped[str] = mapped_column(Unicode(255), default="Unavailable")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class ConsultationNote(Base):
    """Doctor-authored, timestamped consultation note; original author is immutable."""
    __tablename__ = "consultation_notes"

    id: Mapped[int] = mapped_column(primary_key=True)
    patient_id: Mapped[int] = mapped_column(ForeignKey("patients.id"), index=True)
    doctor_id: Mapped[int] = mapped_column(ForeignKey("doctors.id"), index=True)
    appointment_id: Mapped[int | None] = mapped_column(ForeignKey("appointments.id"), index=True)
    diagnosis: Mapped[str] = mapped_column(Unicode(1000), default="")
    note: Mapped[str] = mapped_column(UnicodeText)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Prescription(Base):
    """Prescription record authored by a doctor. This stores an order, not e-prescribing."""
    __tablename__ = "prescriptions"

    id: Mapped[int] = mapped_column(primary_key=True)
    patient_id: Mapped[int] = mapped_column(ForeignKey("patients.id"), index=True)
    doctor_id: Mapped[int] = mapped_column(ForeignKey("doctors.id"), index=True)
    appointment_id: Mapped[int | None] = mapped_column(ForeignKey("appointments.id"), index=True)
    medication_name: Mapped[str] = mapped_column(Unicode(255))
    dose: Mapped[str] = mapped_column(Unicode(128))
    frequency: Mapped[str] = mapped_column(Unicode(128))
    duration: Mapped[str] = mapped_column(Unicode(128))
    instructions: Mapped[str] = mapped_column(UnicodeText, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class DoctorPatientAssignment(Base):
    """Access grant: a doctor may only see patients assigned to them."""

    __tablename__ = "doctor_patient_assignments"
    __table_args__ = (UniqueConstraint("doctor_id", "patient_id"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    doctor_id: Mapped[int] = mapped_column(ForeignKey("doctors.id"), index=True)
    patient_id: Mapped[int] = mapped_column(ForeignKey("patients.id"), index=True)
    granted_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class MedicalHistoryEntry(Base):
    __tablename__ = "medical_history"

    id: Mapped[int] = mapped_column(primary_key=True)
    patient_id: Mapped[int] = mapped_column(ForeignKey("patients.id"), index=True)
    category: Mapped[str] = mapped_column(Unicode(64))  # diagnosis, surgery, family, lifestyle, symptom...
    description: Mapped[str] = mapped_column(UnicodeText)
    onset_date: Mapped[date | None] = mapped_column(Date)
    source: Mapped[str] = mapped_column(Unicode(32), default="patient")  # patient | doctor | ai_extracted
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    patient: Mapped[Patient] = relationship(back_populates="history")


class PatientMemory(Base):
    """Long-term memory: durable facts distilled from conversations."""

    __tablename__ = "patient_memories"

    id: Mapped[int] = mapped_column(primary_key=True)
    patient_id: Mapped[int] = mapped_column(ForeignKey("patients.id"), index=True)
    fact: Mapped[str] = mapped_column(UnicodeText)
    category: Mapped[str] = mapped_column(Unicode(64), default="general")
    source_conversation_id: Mapped[int | None] = mapped_column(ForeignKey("conversations.id"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    # Set when the patient later said this is no longer true (kept, not deleted, so the record stays auditable).
    outdated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True, default=None)

    patient: Mapped[Patient] = relationship(back_populates="memories")


class Conversation(Base):
    __tablename__ = "conversations"

    id: Mapped[int] = mapped_column(primary_key=True)
    patient_id: Mapped[int] = mapped_column(ForeignKey("patients.id"), index=True)
    chat_type: Mapped[ChatType] = mapped_column(Enum(ChatType))
    title: Mapped[str] = mapped_column(Unicode(255), default="New consultation")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    patient: Mapped[Patient] = relationship(back_populates="conversations")
    messages: Mapped[list["Message"]] = relationship(
        back_populates="conversation", cascade="all, delete-orphan", order_by="Message.id"
    )


class Message(Base):
    __tablename__ = "messages"

    id: Mapped[int] = mapped_column(primary_key=True)
    conversation_id: Mapped[int] = mapped_column(ForeignKey("conversations.id"), index=True)
    role: Mapped[str] = mapped_column(Unicode(16))  # user | assistant
    content: Mapped[str] = mapped_column(UnicodeText)
    language: Mapped[str | None] = mapped_column(Unicode(8))
    citations: Mapped[list] = mapped_column(JSON, default=list)
    flags: Mapped[dict] = mapped_column(JSON, default=dict)  # emergency, specialist_referral, trace_id...
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    conversation: Mapped[Conversation] = relationship(back_populates="messages")


class Document(Base):
    __tablename__ = "documents"

    id: Mapped[int] = mapped_column(primary_key=True)
    patient_id: Mapped[int] = mapped_column(ForeignKey("patients.id"), index=True)
    kind: Mapped[DocumentKind] = mapped_column(Enum(DocumentKind))
    filename: Mapped[str] = mapped_column(Unicode(255))
    content_type: Mapped[str] = mapped_column(Unicode(128))
    storage_uri: Mapped[str] = mapped_column(String(1024))
    status: Mapped[ProcessingStatus] = mapped_column(Enum(ProcessingStatus), default=ProcessingStatus.uploaded)
    extracted_text: Mapped[str | None] = mapped_column(UnicodeText)
    extracted_data: Mapped[dict] = mapped_column(JSON, default=dict)  # structured labs, findings...
    uploaded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    patient: Mapped[Patient] = relationship(back_populates="documents")


class LabResult(Base):
    """One lab value, kept as a time series. Values read from a document wait for the patient to confirm them."""
    __tablename__ = "lab_results"

    id: Mapped[int] = mapped_column(primary_key=True)
    patient_id: Mapped[int] = mapped_column(ForeignKey("patients.id"), index=True)
    document_id: Mapped[int | None] = mapped_column(ForeignKey("documents.id"), index=True)
    test_code: Mapped[str | None] = mapped_column(Unicode(32), index=True)  # standard name (crp, anti_ccp...) or None
    test_name: Mapped[str] = mapped_column(Unicode(255))                    # as written on the report
    value_text: Mapped[str] = mapped_column(Unicode(64))
    value_num: Mapped[float | None] = mapped_column(Float)
    unit: Mapped[str] = mapped_column(Unicode(32), default="")
    reference_range: Mapped[str] = mapped_column(Unicode(64), default="")
    flag: Mapped[str] = mapped_column(Unicode(16), default="unknown")       # high | low | normal | unknown
    taken_on: Mapped[date | None] = mapped_column(Date)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class JointMapEntry(Base):
    """Joints the patient marked as tender or swollen, saved each time a marked map is sent in the RA chat."""
    __tablename__ = "joint_map_entries"

    id: Mapped[int] = mapped_column(primary_key=True)
    patient_id: Mapped[int] = mapped_column(ForeignKey("patients.id"), index=True)
    marks: Mapped[dict] = mapped_column(JSON, default=dict)  # {"hand_left_mcp_2": ["swollen"], ...}
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class DoctorReport(Base):
    __tablename__ = "doctor_reports"

    id: Mapped[int] = mapped_column(primary_key=True)
    patient_id: Mapped[int] = mapped_column(ForeignKey("patients.id"), index=True)
    language: Mapped[str] = mapped_column(Unicode(8), default="en")
    content_markdown: Mapped[str] = mapped_column(UnicodeText)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    patient: Mapped[Patient] = relationship(back_populates="reports")


class AuditLog(Base):
    """Every access to patient data by someone other than the patient is logged."""

    __tablename__ = "audit_log"

    id: Mapped[int] = mapped_column(primary_key=True)
    actor_user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
    patient_id: Mapped[int | None] = mapped_column(ForeignKey("patients.id"), index=True)
    action: Mapped[str] = mapped_column(Unicode(64))
    detail: Mapped[str | None] = mapped_column(UnicodeText)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


# ---------------- Curated knowledge base (provenance + versioning) ----------------
class ReusePolicy(str, enum.Enum):
    ingest = "ingest"                            # public domain / clearly permitted → index full text
    ingest_after_review = "ingest_after_review"  # licence must be checked by a human before indexing
    link_only = "link_only"                      # copyrighted → never store text; cite as further reading


class ReviewStatus(str, enum.Enum):
    pending = "pending"
    approved = "approved"
    rejected = "rejected"


class KnowledgeSource(Base):
    """One row of the source registry (data/sources/*.csv)."""

    __tablename__ = "kb_sources"

    id: Mapped[int] = mapped_column(primary_key=True)
    source_code: Mapped[str] = mapped_column(Unicode(32), unique=True, index=True)  # e.g. S005
    specialty: Mapped[str] = mapped_column(Unicode(64), index=True)                 # rheumatoid_arthritis
    tier: Mapped[str] = mapped_column(Unicode(32))                                  # patient | clinical | tests | drug_label
    title: Mapped[str] = mapped_column(Unicode(512))
    publisher: Mapped[str] = mapped_column(Unicode(255))
    url: Mapped[str] = mapped_column(String(1024))
    doc_type: Mapped[str] = mapped_column(Unicode(64))
    audience: Mapped[str] = mapped_column(Unicode(32))
    license_note: Mapped[str] = mapped_column(UnicodeText, default="")
    reuse_policy: Mapped[ReusePolicy] = mapped_column(Enum(ReusePolicy))
    refresh_days: Mapped[int] = mapped_column(Integer, default=30)
    enabled: Mapped[bool] = mapped_column(default=True)
    url_status: Mapped[str] = mapped_column(Unicode(64), default="not-checked")
    last_checked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    last_error: Mapped[str | None] = mapped_column(UnicodeText)

    documents: Mapped[list["KnowledgeDocument"]] = relationship(back_populates="source", cascade="all, delete-orphan")


class KnowledgeDocument(Base):
    """One fetched version of one page/label/PDF. Old versions are kept for audit."""

    __tablename__ = "kb_documents"
    __table_args__ = (UniqueConstraint("source_id", "url", "version"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    source_id: Mapped[int] = mapped_column(ForeignKey("kb_sources.id"), index=True)
    url: Mapped[str] = mapped_column(String(1024), index=True)          # canonical citation URL
    version: Mapped[int] = mapped_column(Integer, default=1)
    is_current: Mapped[bool] = mapped_column(default=True, index=True)
    title: Mapped[str] = mapped_column(Unicode(512))
    language: Mapped[str] = mapped_column(Unicode(8), default="en")
    publication_date: Mapped[str | None] = mapped_column(Unicode(32))
    content_hash: Mapped[str] = mapped_column(String(64), index=True)
    content_markdown: Mapped[str] = mapped_column(UnicodeText)
    raw_uri: Mapped[str | None] = mapped_column(String(1024))           # preserved original (HTML/PDF/XML)
    http_etag: Mapped[str | None] = mapped_column(Unicode(255))
    http_last_modified: Mapped[str | None] = mapped_column(Unicode(64))
    extra: Mapped[dict] = mapped_column(JSON, default=dict)              # e.g. DailyMed setid, spl_version
    review_status: Mapped[ReviewStatus] = mapped_column(Enum(ReviewStatus), default=ReviewStatus.pending)
    reviewed_by: Mapped[str | None] = mapped_column(Unicode(255))
    indexed_chunk_ids: Mapped[list] = mapped_column(JSON, default=list)
    fetched_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    last_crawled_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    source: Mapped[KnowledgeSource] = relationship(back_populates="documents")
