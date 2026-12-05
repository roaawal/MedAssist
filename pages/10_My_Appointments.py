"""Doctor appointments and post-visit clinical reports."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import streamlit as st
from sqlalchemy import select

from medassist.auth import can_access_patient
from medassist.db import repository as repo
from medassist.db.models import ConsultationNote, Doctor, Role
from medassist.db.session import session_scope
from medassist.ui import require_role, setup_page

lang = setup_page("doctor_appointments")
user = require_role(lang, Role.doctor)
if not user.doctor_id:
    st.error("This account is not linked to a doctor profile. Contact an administrator.")
    st.stop()

st.title("My Appointments")
st.caption(
    "Review your appointments, confirm requests, and write a doctor-authored report after each visit."
)

status_filter = st.multiselect(
    "Appointment status",
    ["pending", "confirmed", "completed", "cancelled"],
    default=["pending", "confirmed", "completed"],
    key=f"doctor_appt_filter_{user.doctor_id}",
)

rerun_after_commit = False

with session_scope() as db:
    appointments = repo.doctor_appointments(db, user.doctor_id, status_filter or None)
    visible_count = 0

    if not appointments:
        st.info("No appointments for the selected status.")

    for appt in appointments:
        # Access to the patient's records starts when the doctor confirms. A pending request is still listed, with
        # only what the patient sent in it (name, patient ID, time, reason), so the doctor can confirm it.
        if appt.status != "pending" and not can_access_patient(db, user, appt.patient_id):
            continue

        patient = repo.get_patient(db, appt.patient_id)
        if not patient:
            continue

        visible_count += 1
        patient_name = patient.user.full_name
        patient_code = patient.patient_code

        with st.container(border=True):
            left, right = st.columns([3, 2])
            left.markdown(f"**{patient_name}** · `{patient_code}`")
            left.write(appt.scheduled_at.strftime("%A, %d %B %Y · %H:%M"))
            left.caption(appt.reason or "No reason provided")
            right.markdown(f"**Status: {appt.status.upper()}**")

            if appt.status == "pending":
                if right.button(
                    "Confirm appointment",
                    key=f"doctor_confirm_{appt.id}",
                    type="primary",
                ):
                    changed = repo.update_appointment_status(
                        db, appt.id, user.doctor_id, "confirmed"
                    )
                    if changed:
                        # Confirmation also grants this doctor access to this patient.
                        doctor = db.get(Doctor, user.doctor_id)
                        if doctor:
                            repo.assign_patient(db, doctor, patient)
                        repo.audit(
                            db, user.user_id, "appointment_confirmed",
                            appt.patient_id, f"appointment_id={appt.id}",
                        )
                        st.success("Appointment confirmed. Patient access is now enabled.")
                        rerun_after_commit = True

            if appt.status in {"pending", "confirmed"}:
                if right.button("Cancel appointment", key=f"doctor_cancel_{appt.id}"):
                    repo.update_appointment_status(
                        db, appt.id, user.doctor_id, "cancelled"
                    )
                    repo.audit(
                        db, user.user_id, "appointment_cancelled_by_doctor",
                        appt.patient_id, f"appointment_id={appt.id}",
                    )
                    rerun_after_commit = True

            if appt.status in {"confirmed", "completed"}:
                with st.expander("Post-Visit Doctor Report", expanded=False):
                    st.caption(
                        "Write your clinical documentation from the doctor's perspective. "
                        "The report is saved as a consultation note linked to this patient, doctor, and appointment."
                    )
    
                    with st.form(f"post_visit_report_{appt.id}", clear_on_submit=True):
                        chief_complaint = st.text_area(
                            "Chief complaint",
                            placeholder="Patient's main complaint and relevant duration…",
                        )
                        clinical_findings = st.text_area(
                            "Clinical findings / Examination",
                            placeholder="Relevant history, examination findings, and observations…",
                        )
                        diagnosis = st.text_input(
                            "Diagnosis / Clinical impression",
                            placeholder="Enter the diagnosis or working clinical impression…",
                        )
                        investigations = st.text_area(
                            "Investigations",
                            placeholder="Tests reviewed, ordered, or pending…",
                        )
                        assessment = st.text_area(
                            "Assessment",
                            placeholder="Your clinical assessment and reasoning…",
                        )
                        treatment_plan = st.text_area(
                            "Treatment plan",
                            placeholder="Management plan and instructions…",
                        )
                        follow_up = st.text_area(
                            "Follow-up",
                            placeholder="Follow-up interval, precautions, and return instructions…",
                        )
                        additional_notes = st.text_area(
                            "Additional notes",
                            placeholder="Other relevant clinical documentation…",
                        )
                        complete_visit = st.checkbox(
                            "Mark this appointment as completed after saving the report",
                            value=(appt.status == "confirmed"),
                            key=f"complete_with_report_{appt.id}",
                        )
                        save_report = st.form_submit_button(
                            "Save Post-Visit Report",
                            type="primary",
                            width="stretch",
                        )
    
                    if save_report:
                        sections = [
                            ("Chief complaint", chief_complaint),
                            ("Clinical findings / Examination", clinical_findings),
                            ("Investigations", investigations),
                            ("Assessment", assessment),
                            ("Treatment plan", treatment_plan),
                            ("Follow-up", follow_up),
                            ("Additional notes", additional_notes),
                        ]
                        populated = [(title, value.strip()) for title, value in sections if value.strip()]
                        if not diagnosis.strip() and not populated:
                            st.error("Enter at least a diagnosis or one report section before saving.")
                        else:
                            report_markdown = "\n\n".join(
                                f"### {title}\n{value}" for title, value in populated
                            )
                            if not report_markdown:
                                report_markdown = "Clinical report saved with diagnosis only."
                            db.add(
                                ConsultationNote(
                                    patient_id=appt.patient_id,
                                    doctor_id=user.doctor_id,
                                    appointment_id=appt.id,
                                    diagnosis=diagnosis.strip(),
                                    note=report_markdown,
                                )
                            )
                            repo.audit(
                                db,
                                user.user_id,
                                "post_visit_report_created",
                                appt.patient_id,
                                f"appointment_id={appt.id}; diagnosis_present={bool(diagnosis.strip())}",
                            )
                            if complete_visit and appt.status != "completed":
                                appt.status = "completed"
                                repo.audit(
                                    db, user.user_id, "appointment_completed_with_report",
                                    appt.patient_id, f"appointment_id={appt.id}",
                                )
                            st.success(
                                "Post-visit report saved and linked to the patient, doctor, and appointment."
                                + (" Appointment marked completed." if complete_visit else "")
                            )
                            rerun_after_commit = True
    
                    # Show previous reports for this specific appointment.
                    prior_notes = list(
                        db.scalars(
                            select(ConsultationNote)
                            .where(
                                ConsultationNote.appointment_id == appt.id,
                                ConsultationNote.doctor_id == user.doctor_id,
                            )
                            .order_by(ConsultationNote.created_at.desc())
                        )
                    )
                    if prior_notes:
                        with st.expander(f"Previous reports for this appointment ({len(prior_notes)})"):
                            for note in prior_notes:
                                st.caption(
                                    f"{note.created_at:%Y-%m-%d %H:%M} · "
                                    f"Diagnosis: {note.diagnosis or 'Not specified'}"
                                )
                                st.markdown(note.note)

                with st.expander("Prescriptions", expanded=False):
                    st.caption(
                        "Medicines you prescribe for this visit. The patient sees them on their Doctor Report page. "
                        "This is a record for the patient, not an electronic prescription sent to a pharmacy."
                    )
                    with st.form(f"prescription_{appt.id}", clear_on_submit=True):
                        rx_name = st.text_input("Medicine", placeholder="e.g. Methotrexate (or the brand name)")
                        rx_cols = st.columns(3)
                        rx_dose = rx_cols[0].text_input("Dose", placeholder="e.g. 15 mg")
                        rx_frequency = rx_cols[1].text_input("How often", placeholder="e.g. once a week")
                        rx_duration = rx_cols[2].text_input("For how long", placeholder="e.g. 3 months")
                        rx_instructions = st.text_area(
                            "Instructions", placeholder="e.g. take with food; folic acid the next day"
                        )
                        add_rx = st.form_submit_button("Add prescription", type="primary")

                    if add_rx:
                        fields = [rx_name, rx_dose, rx_frequency, rx_duration]
                        if not all(value.strip() for value in fields):
                            st.error("Enter the medicine, dose, how often and for how long.")
                        else:
                            try:
                                repo.add_prescription(
                                    db, user.doctor_id, appt.patient_id, rx_name.strip(), rx_dose.strip(),
                                    rx_frequency.strip(), rx_duration.strip(), rx_instructions.strip(),
                                    appointment_id=appt.id,
                                )
                            except PermissionError as exc:
                                st.error(str(exc))
                            else:
                                repo.audit(db, user.user_id, "prescription_added", appt.patient_id,
                                           f"appointment_id={appt.id}")
                                st.success(f"Prescription for {rx_name.strip()} saved.")
                                rerun_after_commit = True

                    visit_rx = [rx for rx in repo.list_prescriptions(db, user.doctor_id, appt.patient_id)
                                if rx.appointment_id == appt.id]
                    for rx in visit_rx:
                        st.markdown(f"**{rx.medication_name}** · {rx.dose} · {rx.frequency} · {rx.duration}")
                        if rx.instructions:
                            st.caption(rx.instructions)

    if visible_count == 0 and appointments:
        st.info("No appointments are visible under your current patient-access permissions.")

# Commit happens when session_scope exits; rerun only afterwards.
if rerun_after_commit:
    st.rerun()
