"""Doctor-only weekly availability and time-off management."""
import sys
from datetime import date, timedelta, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import streamlit as st
from medassist.db import repository as repo
from medassist.db.models import Role
from medassist.db.session import session_scope
from medassist.ui import require_role, setup_page

lang = setup_page("doctor_availability")
user = require_role(lang, Role.doctor)
if not user.doctor_id:
    st.error("This account is not linked to a doctor profile.")
    st.stop()

st.caption("Set recurring working hours and holidays. Patients can book only generated 30-minute slots.")
weekdays = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

with st.form(f"doctor_availability_form_{user.doctor_id}", clear_on_submit=True):
    day = st.selectbox("Weekday", range(7), format_func=lambda value: weekdays[value])
    col1, col2 = st.columns(2)
    start = col1.time_input("Start time", value=time(9, 0), step=900)
    end = col2.time_input("End time", value=time(17, 0), step=900)
    submitted = st.form_submit_button("Add working hours", type="primary")

with session_scope() as db:
    if submitted:
        try:
            repo.add_doctor_availability(db, user.doctor_id, day, start, end, 30)
            st.success("Working hours saved.")
        except ValueError as exc:
            st.error(str(exc))

    st.subheader("My weekly schedule")
    rules = repo.doctor_availability_rules(db, user.doctor_id)
    if not rules:
        st.info("No working hours configured yet.")
    for rule in rules:
        col1, col2 = st.columns([4, 1])
        col1.write(
            f"**{weekdays[rule.weekday]}** · {rule.start_time:%H:%M}–{rule.end_time:%H:%M} · "
            f"{rule.slot_minutes}-minute slots"
        )
        if col2.button("Remove", key=f"remove_doctor_rule_{rule.id}"):
            repo.remove_doctor_availability(db, user.doctor_id, rule.id)
            st.rerun()

    st.divider()
    st.subheader("Holidays and time off")
    with st.form(f"doctor_timeoff_form_{user.doctor_id}", clear_on_submit=True):
        col1, col2 = st.columns(2)
        date_from = col1.date_input("From", value=date.today() + timedelta(days=7))
        date_to = col2.date_input("Through", value=date.today() + timedelta(days=7))
        reason = st.text_input("Reason", value="Holiday")
        save_off = st.form_submit_button("Save time off")
    if save_off:
        try:
            repo.add_doctor_time_off(db, user.doctor_id, date_from, date_to, reason)
            st.success("Time off saved; booking slots will be blocked for these dates.")
            st.rerun()
        except ValueError as exc:
            st.error(str(exc))

    for off in repo.doctor_time_off(db, user.doctor_id, date.today()):
        st.write(f"Unavailable: **{off.start_date}** to **{off.end_date}** · {off.reason}")
