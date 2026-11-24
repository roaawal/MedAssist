"""Patient appointment booking with live doctor availability and appointment history."""
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import streamlit as st  # noqa: E402

from medassist.auth import can_access_patient  # noqa: E402
from medassist.db import repository as repo  # noqa: E402
from medassist.db.models import Appointment, Role  # noqa: E402
from medassist.db.session import session_scope  # noqa: E402
from medassist.ui import require_role, setup_page  # noqa: E402

lang = setup_page("appointments")
user = require_role(lang, Role.patient)

st.subheader("Book an appointment")
st.caption("Choose a doctor and date to see the times that doctor has made available. Requests are pending until the doctor confirms them.")

with session_scope() as db:
    doctors = repo.list_active_doctors(db)
    if not doctors:
        st.info("No doctors are currently available. Please contact the clinic administrator.")
    else:
        doctor_options = {f"Dr. {d.user.full_name} — {d.specialty}": d.id for d in doctors}
        selected_label = st.selectbox("Choose doctor", list(doctor_options), key="booking_doctor")
        selected_doctor_id = doctor_options[selected_label]
        appointment_day = st.date_input(
            "Choose appointment date", min_value=date.today(),
            value=date.today() + timedelta(days=1), key="booking_date",
        )
        available_slots = repo.available_doctor_slots(db, selected_doctor_id, appointment_day)
        slot_labels = {slot.strftime("%H:%M"): slot for slot in available_slots}

        if slot_labels:
            st.success(f"{len(slot_labels)} available time(s) on {appointment_day.strftime('%A, %d %B %Y')}")
            selected_slot = st.selectbox("Available times", list(slot_labels), index=None,
                                         placeholder="Select an available time", key="booking_slot")
            with st.form("book_appointment", clear_on_submit=True):
                reason = st.text_area("Reason for visit (optional)", max_chars=1000)
                submitted = st.form_submit_button("Request appointment", type="primary", width="stretch")
            if submitted:
                scheduled = slot_labels.get(selected_slot) if selected_slot else None
                if scheduled is None:
                    st.error("Please select an available time.")
                elif scheduled <= datetime.now():
                    st.error("Please choose a future date and time.")
                elif not can_access_patient(db, user, user.patient_id):
                    st.error("Your patient account could not be verified.")
                else:
                    try:
                        booking = repo.create_appointment(
                            db, user.patient_id, selected_doctor_id, scheduled, reason.strip()
                        )
                        repo.audit(db, user.user_id, "appointment_booked", user.patient_id,
                                   f"appointment_id={booking.id}; doctor_id={selected_doctor_id}")
                        # Do not call st.rerun() inside session_scope().
                        # session_scope commits only after this block exits; Streamlit's
                        # rerun exception would otherwise trigger its rollback handler.
                        st.success("Appointment request submitted. The doctor will review it.")
                    except ValueError as exc:
                        st.warning(str(exc))
        else:
            st.warning("No available times for this doctor on the selected date. Try another date or doctor.")
            st.caption("Doctors publish their weekly working hours and time off from the Doctor Portal.")

st.divider()
st.subheader("My appointments")
with session_scope() as db:
    if not can_access_patient(db, user, user.patient_id):
        st.error("You are not authorized to view these appointments.")
        st.stop()
    appointments = repo.patient_appointments(db, user.patient_id)
    if not appointments:
        st.info("You have not booked any appointments yet.")
    for appt in appointments:
        doctor = repo.get_doctor(db, appt.doctor_id)
        doctor_name = doctor.user.full_name if doctor else "Doctor"
        with st.container(border=True):
            c1, c2 = st.columns([3, 1])
            c1.markdown(f"**Dr. {doctor_name}** · {doctor.specialty if doctor else ''}")
            c2.markdown(f"**{appt.status.upper()}**")
            st.write(appt.scheduled_at.strftime("%A, %d %B %Y · %H:%M"))
            if appt.reason:
                st.caption(appt.reason)
            if appt.status in {"pending", "confirmed"}:
                if st.button("Cancel request", key=f"cancel_{appt.id}"):
                    current = db.get(Appointment, appt.id)
                    if current and current.patient_id == user.patient_id and current.status in {"pending", "confirmed"}:
                        current.status = "cancelled"
                        repo.audit(db, user.user_id, "appointment_cancelled", user.patient_id,
                                   f"appointment_id={appt.id}")
                        st.success("Appointment cancelled.")
                        st.rerun()
