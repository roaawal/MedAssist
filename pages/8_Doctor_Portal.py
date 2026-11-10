import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import streamlit as st  # noqa: E402

from medassist.auth import can_access_patient  # noqa: E402
from medassist.db import repository as repo  # noqa: E402
from medassist.db.models import Role  # noqa: E402
from medassist.db.session import session_scope  # noqa: E402
from medassist.documents import storage  # noqa: E402
from medassist.ui import render_document_data, render_sources, require_role, setup_page  # noqa: E402

lang = setup_page("doctor_portal")
user = require_role(lang, Role.doctor, Role.admin)

with session_scope() as db:
    patients = repo.assigned_patients(db, user.doctor_id) if user.doctor_id else []
    if not patients:
        st.info("No patients assigned to you yet.")
        st.stop()
    options = {p.id: f"{p.patient_code} · {p.user.full_name}" for p in patients}
    pid = st.selectbox("Patient", list(options), format_func=options.get)

    if not can_access_patient(db, user, pid):  # defence in depth
        st.error("Access denied")
        st.stop()
    repo.audit(db, user.user_id, "view_patient_record", pid)

    p = repo.get_patient(db, pid)
    tabs = st.tabs(["Profile & history", "Investigations", "AI reports", "Consultations"])

    with tabs[0]:
        st.json(repo.patient_profile_dict(p))
        for h in repo.list_history(db, pid):
            st.markdown(f"- **{h.category}** · {h.description} ({h.source}, {h.created_at:%Y-%m-%d})")
        with st.form("add_note", clear_on_submit=True):
            note = st.text_area("Add clinical history entry")
            if st.form_submit_button("Add") and note.strip():
                repo.add_history(db, pid, "diagnosis", note.strip(), source="doctor")
                repo.audit(db, user.user_id, "add_history", pid)
                db.commit()  # st.rerun() aborts the script, so commit explicitly first
                st.rerun()

    with tabs[1]:
        for d in repo.list_documents(db, pid):
            with st.expander(f"{d.uploaded_at:%Y-%m-%d} · {d.kind.value} · {d.filename}"):
                if d.content_type.startswith("image/"):
                    try:
                        st.image(storage.load(d.storage_uri), alt="Patient-uploaded medical image")
                    except Exception as exc:
                        st.warning(f"Cannot load image: {exc}")
                render_document_data(d.extracted_data)

    with tabs[2]:
        st.caption("AI-generated from patient-provided data — verify clinically.")
        for r in repo.list_reports(db, pid):
            with st.expander(f"{r.created_at:%Y-%m-%d %H:%M} · {r.language}"):
                st.markdown(r.content_markdown)

    with tabs[3]:
        for c in p.conversations:
            with st.expander(f"{c.created_at:%Y-%m-%d} · {c.chat_type.value} · {c.title}"):
                for m in c.messages:
                    flag = " 🚨" if (m.flags or {}).get("emergency") else ""
                    st.markdown(f"**{m.role}{flag}:** {m.content}")
                    if m.role == "assistant":
                        render_sources(m.citations or [], lang)
