"""MedAssist – Streamlit entry point: the sidebar navigation. The home page (login / registration) is pages/0_Home.py.

Run:  streamlit run app.py

st.navigation replaces Streamlit's automatic list of pages/, so the pages can be grouped: the specialist chats sit
in one section that opens and closes when its header is clicked. A new specialist chat goes into that section.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import streamlit as st  # noqa: E402

from medassist.db.models import Role  # noqa: E402
from medassist.i18n import t  # noqa: E402
from medassist.ui import current_user  # noqa: E402


def _nav_language() -> str:
    """The language the page will use. The switch's callback runs only when the page does, after this, so a click
    is read from the switch's own value; just after sign-in the patient's saved language wins."""
    if st.session_state.get("pending_user_language") in ("en", "ar"):
        return st.session_state["pending_user_language"]
    choice = st.session_state.get("ui_language_choice")
    if choice in ("English", "العربية"):
        return "en" if choice == "English" else "ar"
    return st.session_state.get("ui_lang", "en")


lang = _nav_language()
page = lambda path, key, icon, **kw: st.Page(path, title=t(key, lang), icon=icon, **kw)  # noqa: E731

sections = {
    "": [
        page("pages/0_Home.py", "nav_home", ":material/home:", default=True),
        page("pages/1_General_Chat.py", "nav_general", ":material/chat:"),
    ],
    t("nav_specialists", lang): [
        page("pages/2_RA_Specialist.py", "nav_ra", ":material/medical_information:"),
        page("pages/6_Lung_Cancer.py", "nav_lung", ":material/pulmonology:"),
    ],
    t("nav_my_health", lang): [
        page("pages/3_Profile.py", "nav_profile", ":material/person:"),
        page("pages/4_My_Results.py", "nav_results", ":material/monitoring:"),
        page("pages/5_Doctor_Report.py", "nav_report", ":material/description:"),
        page("pages/7_Hospitals.py", "nav_hospitals", ":material/local_hospital:"),
    ],
}
user = current_user()
if user is not None and user.role == Role.admin:
    sections[t("nav_admin", lang)] = [page("pages/9_Knowledge_Base.py", "nav_kb", ":material/library_books:")]

st.navigation(sections).run()
