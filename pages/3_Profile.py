import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import streamlit as st  # noqa: E402

from medassist import brands  # noqa: E402
from medassist.db import repository as repo  # noqa: E402
from medassist.db.models import Role  # noqa: E402
from medassist.db.session import session_scope  # noqa: E402
from medassist.ui import require_role, setup_page  # noqa: E402

lang = setup_page("profile")
user = require_role(lang, Role.patient)


def _split(text: str) -> list[str]:
    return [x.strip() for x in text.split(",") if x.strip()]


with session_scope() as db:
    p = repo.get_patient(db, user.patient_id)
    st.subheader(f"🆔 {p.patient_code}")
    with st.form("profile"):
        dob = st.date_input("Date of birth", value=p.date_of_birth, min_value=date(1900, 1, 1), max_value=date.today())
        sex = st.selectbox("Sex", ["", "female", "male"], index=["", "female", "male"].index(p.sex or ""))
        city = st.text_input("City", p.city or "")
        allergies = st.text_input("Allergies (comma-separated)", ", ".join(p.allergies or []))
        conditions = st.text_input("Chronic conditions (comma-separated)", ", ".join(p.chronic_conditions or []))
        meds = st.text_input("Current medications (comma-separated)", ", ".join(p.current_medications or []))
        if st.form_submit_button("Save"):
            p.date_of_birth, p.sex, p.city = dob, sex or None, city or None
            p.allergies, p.chronic_conditions, p.current_medications = _split(allergies), _split(conditions), _split(meds)
            st.success("Saved")
    # Brand names patients know from the box, shown with the usual generic name (the list is not yet pharmacist-checked).
    recognised = [m for m in brands.annotate(p.current_medications or []) if "(usually " in m]
    if recognised:
        st.caption("Recognised brands: " + "; ".join(recognised)
                   + ". Confirm the active ingredient with your pharmacist; strengths and combinations differ.")

    st.subheader("Medical history")
    with st.form("history", clear_on_submit=True):
        cat = st.selectbox("Category", ["diagnosis", "surgery", "symptom", "family", "lifestyle", "other"])
        desc = st.text_area("Description")
        if st.form_submit_button("Add") and desc.strip():
            repo.add_history(db, p.id, cat, desc.strip())
    for h in repo.list_history(db, p.id):
        st.markdown(f"- **{h.category}** · {h.description} <small>({h.source}, {h.created_at:%Y-%m-%d})</small>",
                    unsafe_allow_html=True)

    st.subheader("What MedAssist remembers about you")
    st.caption("Facts distilled from your consultations. Delete anything incorrect.")
    from html import escape

    for m in repo.recent_memories(db, p.id, 100):
        c1, c2 = st.columns([10, 1])
        c1.markdown(f"- {escape(m.fact)} <small>({escape(m.category)}, {m.created_at:%Y-%m-%d})</small>",
                    unsafe_allow_html=True)
        if c2.button("🗑", key=f"mem{m.id}"):
            db.delete(m)
            db.commit()  # st.rerun() aborts the script, so commit explicitly first
            st.rerun()
    retired = repo.recent_memories(db, p.id, 100, outdated=True)
    if retired:
        with st.expander(f"No longer current ({len(retired)})"):
            st.caption("You told MedAssist these changed. They are kept for your history but no longer used in answers.")
            for m in retired:
                st.markdown(f"- ~~{escape(m.fact)}~~ <small>({escape(m.category)}, until {m.outdated_at:%Y-%m-%d})"
                            "</small>", unsafe_allow_html=True)
