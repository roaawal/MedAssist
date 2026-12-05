"""Doctor features from commit 92dcc9a: weekly hours, time off, bookable slots, appointments, notes, prescriptions."""
import uuid
from datetime import date, datetime, time, timedelta

import pytest

from medassist.auth import register_doctor, register_patient
from medassist.db import repository as repo
from medassist.db.session import init_db, session_scope


def _next(weekday: int) -> date:
    """The next date (at least a week out, so every slot is in the future) falling on `weekday`."""
    d = date.today() + timedelta(days=7)
    return d + timedelta(days=(weekday - d.weekday()) % 7)


@pytest.fixture
def clinic():
    init_db()
    tag = uuid.uuid4().hex[:8]
    with session_scope() as db:
        doctor = register_doctor(db, f"d{tag}@x.test", "pw-123456", "Dr Test", "Rheumatology")
        other = register_doctor(db, f"o{tag}@x.test", "pw-123456", "Dr Other", "Oncology")
        patient = register_patient(db, f"p{tag}@x.test", "pw-123456", "Pat", "en")
        repo.add_doctor_availability(db, doctor.id, 0, time(9, 0), time(10, 30))  # Mondays 09:00-10:30
        return doctor.id, other.id, patient.id


def test_slots_follow_weekly_hours(clinic):
    doctor_id, _, _ = clinic
    monday = _next(0)
    with session_scope() as db:
        slots = repo.available_doctor_slots(db, doctor_id, monday)
        assert [s.time() for s in slots] == [time(9, 0), time(9, 30), time(10, 0)]
        assert repo.available_doctor_slots(db, doctor_id, monday + timedelta(days=1)) == []  # no Tuesday hours


def test_time_off_removes_the_day(clinic):
    doctor_id, _, _ = clinic
    monday = _next(0)
    with session_scope() as db:
        repo.add_doctor_time_off(db, doctor_id, monday, monday, "Conference")
        assert repo.available_doctor_slots(db, doctor_id, monday) == []
        with pytest.raises(ValueError):
            repo.add_doctor_time_off(db, doctor_id, monday, monday - timedelta(days=1))


def test_invalid_hours_are_refused(clinic):
    doctor_id, _, _ = clinic
    with session_scope() as db:
        with pytest.raises(ValueError):
            repo.add_doctor_availability(db, doctor_id, 1, time(12, 0), time(11, 0))
        with pytest.raises(ValueError):
            repo.add_doctor_availability(db, doctor_id, 7, time(9, 0), time(10, 0))


def test_a_booked_slot_is_no_longer_offered_and_cannot_be_booked_twice(clinic):
    doctor_id, _, patient_id = clinic
    at = datetime.combine(_next(0), time(9, 30))
    with session_scope() as db:
        appt = repo.create_appointment(db, patient_id, doctor_id, at, "Joint pain")
        assert appt.status == "pending"
        # Only the booked half hour is taken: 09:00 and 10:00 (right before and after it) stay free.
        assert [s.time() for s in repo.available_doctor_slots(db, doctor_id, at.date())] == [time(9, 0), time(10, 0)]
        with pytest.raises(ValueError):
            repo.create_appointment(db, patient_id, doctor_id, at, "again")
        with pytest.raises(ValueError):  # not one of the doctor's slots
            repo.create_appointment(db, patient_id, doctor_id, datetime.combine(at.date(), time(15, 0)), "")


def test_access_starts_when_the_doctor_confirms_not_when_the_patient_books(clinic):
    doctor_id, other_id, patient_id = clinic
    at = datetime.combine(_next(0), time(9, 0))
    with session_scope() as db:
        appt_id = repo.create_appointment(db, patient_id, doctor_id, at, "").id
        assert repo.assigned_patients(db, doctor_id) == []  # pending: no access to the records yet
        assert [a.id for a in repo.doctor_appointments(db, doctor_id, ["pending"])] == [appt_id]  # but listed
        repo.update_appointment_status(db, appt_id, doctor_id, "confirmed")
        assert [p.id for p in repo.assigned_patients(db, doctor_id)] == [patient_id]
        assert repo.assigned_patients(db, other_id) == []


def test_only_the_booked_doctor_can_change_the_status(clinic):
    doctor_id, other_id, patient_id = clinic
    at = datetime.combine(_next(0), time(10, 0))
    with session_scope() as db:
        appt_id = repo.create_appointment(db, patient_id, doctor_id, at, "").id
    with session_scope() as db:
        assert repo.update_appointment_status(db, appt_id, other_id, "confirmed") is False
        assert repo.update_appointment_status(db, appt_id, doctor_id, "confirmed") is True
        with pytest.raises(ValueError):
            repo.update_appointment_status(db, appt_id, doctor_id, "deleted")
    with session_scope() as db:
        assert [a.status for a in repo.patient_appointments(db, patient_id)] == ["confirmed"]
        assert [a.id for a in repo.doctor_appointments(db, doctor_id, ["confirmed"])] == [appt_id]


def test_notes_and_prescriptions_are_per_doctor(clinic):
    doctor_id, other_id, patient_id = clinic
    with session_scope() as db:
        with pytest.raises(PermissionError):  # not this patient's doctor yet
            repo.add_consultation_note(db, doctor_id, patient_id, "note")
        appt = repo.create_appointment(db, patient_id, doctor_id, datetime.combine(_next(0), time(9, 0)), "")
        with pytest.raises(PermissionError):  # booked but not confirmed: still no access
            repo.add_consultation_note(db, doctor_id, patient_id, "note")
        repo.update_appointment_status(db, appt.id, doctor_id, "confirmed")
        repo.add_consultation_note(db, doctor_id, patient_id, "التهاب مفاصل نشط، نبدأ ميثوتركسات")
        repo.add_prescription(db, doctor_id, patient_id, "Methotrexate", "15 mg", "weekly", "3 months")
        with pytest.raises(PermissionError):
            repo.add_prescription(db, other_id, patient_id, "X", "1", "daily", "1 week")
    with session_scope() as db:
        notes = repo.list_consultation_notes(db, doctor_id, patient_id)
        assert len(notes) == 1 and "ميثوتركسات" in notes[0].note  # Arabic is kept as written
        assert [rx.medication_name for rx in repo.list_prescriptions(db, doctor_id, patient_id)] == ["Methotrexate"]
        assert repo.list_consultation_notes(db, other_id, patient_id) == []
        assert repo.list_prescriptions(db, other_id, patient_id) == []


def test_the_patient_sees_every_doctors_prescriptions_with_the_doctor(clinic):
    doctor_id, other_id, patient_id = clinic
    with session_scope() as db:
        appt = repo.create_appointment(db, patient_id, doctor_id, datetime.combine(_next(0), time(9, 0)), "")
        repo.update_appointment_status(db, appt.id, doctor_id, "confirmed")
        repo.add_prescription(db, doctor_id, patient_id, "Cataflam", "50 mg", "twice a day", "5 days",
                              "بعد الأكل", appointment_id=appt.id)
    with session_scope() as db:
        rows = repo.patient_prescriptions(db, patient_id)
        assert [(rx.medication_name, rx.appointment_id, name, specialty) for rx, name, specialty in rows] == [
            ("Cataflam", appt.id, "Dr Test", "Rheumatology")]
        assert rows[0][0].instructions == "بعد الأكل"
        assert repo.patient_prescriptions(db, 999999) == []
