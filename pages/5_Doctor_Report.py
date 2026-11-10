import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import streamlit as st  # noqa: E402

from medassist.db import repository as repo  # noqa: E402
from medassist.db.models import Role  # noqa: E402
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
            st.markdown(r.content_markdown)
            st.download_button("Download (.md)", r.content_markdown, file_name=f"medassist_report_{r.id}.md",
                               key=f"dl{r.id}")
