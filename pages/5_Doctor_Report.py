import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import streamlit as st  # noqa: E402
from sqlalchemy import select  # noqa: E402

from medassist import brands  # noqa: E402
from medassist.db import repository as repo  # noqa: E402
from medassist.db.models import ConsultationNote, Doctor, Role, User  # noqa: E402
from medassist.db.session import session_scope  # noqa: E402
from medassist.reports.doctor_prep import generate_report  # noqa: E402
from medassist.ui import require_role, setup_page  # noqa: E402

lang = setup_page("report")
user = require_role(lang, Role.patient)

report_lang = st.segmented_control(
    "Report language", ["en", "ar"],
    format_func=lambda value: "English" if value == "en" else "العربية",
    default="en" if lang == "en" else "ar", width="content",
)
if st.button("Generate report", icon=":material/description:", type="primary"):
    with st.spinner("Preparing your report…"):
        try:
            generate_report(user.patient_id, report_lang)
        except Exception as exc:
            st.error(f"Could not generate report: {exc}")

with session_scope() as db:
    for i, r in enumerate(repo.list_reports(db, user.patient_id)):
        with st.expander(f"{r.created_at:%Y-%m-%d %H:%M} · {r.language}", expanded=i == 0):
            # The report's own language sets the direction, not a guess from its letters: an Arabic report keeps many
            # English drug and test names. "dir-rtl"/"dir-ltr" keys get the same styling as chat messages (ui.py).
            with st.container(key=f"dir-{'rtl' if r.language == 'ar' else 'ltr'}-report-{r.id}"):
                st.markdown(r.content_markdown)
            st.download_button("Download (.md)", r.content_markdown, file_name=f"medassist_report_{r.id}.md",
                               key=f"dl{r.id}")


# Clinical reports the patient's doctor wrote after a consultation (Clinical AI Chat / My Appointments).
st.divider()
st.subheader("Reports from My Doctor")
st.caption("Clinical reports written by your doctor after consultations. "
           "These are separate from the AI-generated preparation reports above.")

with session_scope() as db:
    visit_reports = list(db.execute(
        select(ConsultationNote, Doctor, User)  # User as a table: selecting Doctor.user returns a flag, not the row
        .join(Doctor, Doctor.id == ConsultationNote.doctor_id)
        .join(User, User.id == Doctor.user_id)
        .where(ConsultationNote.patient_id == user.patient_id)
        .order_by(ConsultationNote.created_at.desc())
    ).all())

    if not visit_reports:
        st.info("Your doctor has not published any visit reports yet.")
    for index, (note, doctor, doctor_user) in enumerate(visit_reports):
        appointment_label = f" · Appointment #{note.appointment_id}" if note.appointment_id is not None else ""
        with st.expander(f"{note.created_at:%Y-%m-%d %H:%M} · Dr. {doctor_user.full_name} · {doctor.specialty}",
                         expanded=index == 0):
            st.caption(f"Visit report{appointment_label}")
            if note.diagnosis:
                st.markdown("**Diagnosis / Clinical impression**")
                st.write(note.diagnosis)
            st.markdown(note.note)
            report_text = (
                f"# Visit report\n\n"
                f"Doctor: Dr. {doctor_user.full_name}\n\n"
                f"Specialty: {doctor.specialty}\n\n"
                f"Date: {note.created_at:%Y-%m-%d %H:%M}\n\n"
                f"Diagnosis: {note.diagnosis or 'Not specified'}\n\n"
                f"{note.note}"
            )
            st.download_button("Download visit report (.md)", data=report_text, file_name=f"visit_report_{note.id}.md",
                               mime="text/markdown", key=f"patient_visit_report_download_{note.id}")


# Medicines the patient's doctors prescribed (written on My Appointments).
st.divider()
st.subheader("Prescriptions from My Doctor")
st.caption("Medicines your doctor prescribed at a visit. Ask your doctor or pharmacist if anything is unclear, "
           "and do not change how you take a medicine without asking your doctor.")

with session_scope() as db:
    prescriptions = repo.patient_prescriptions(db, user.patient_id)
    if not prescriptions:
        st.info("Your doctor has not added any prescriptions yet.")
    for rx, doctor_name, specialty in prescriptions:
        with st.container(border=True):
            medicine = brands.annotate([rx.medication_name])[0]  # "Cataflam (usually diclofenac)"
            st.markdown(f"**{medicine}** · {rx.dose} · {rx.frequency} · {rx.duration}")
            if rx.instructions:
                st.write(rx.instructions)
            st.caption(f"Dr. {doctor_name} · {specialty} · {rx.created_at:%Y-%m-%d}")
