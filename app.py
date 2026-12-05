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

PAGES = {  # path → (title key, icon)
    "pages/0_Home.py": ("nav_home", ":material/home:"),
    "pages/1_General_Chat.py": ("nav_general", ":material/chat:"),
    "pages/2_RA_Specialist.py": ("nav_ra", ":material/medical_information:"),
    "pages/6_Lung_Cancer.py": ("nav_lung", ":material/pulmonology:"),
    "pages/3_Profile.py": ("nav_profile", ":material/person:"),
    "pages/4_My_Results.py": ("nav_results", ":material/monitoring:"),
    "pages/5_Doctor_Report.py": ("nav_report", ":material/description:"),
    "pages/6_Appointments.py": ("appointments", ":material/calendar_month:"),
    "pages/7_Hospitals.py": ("nav_hospitals", ":material/local_hospital:"),
    "pages/8_Clinical_AI_Chat.py": ("doctor_clinical_chat", ":material/chat:"),
    "pages/10_My_Appointments.py": ("doctor_appointments", ":material/calendar_month:"),
    "pages/11_My_Availability.py": ("doctor_availability", ":material/schedule:"),
    "pages/9_Knowledge_Base.py": ("nav_kb", ":material/library_books:"),
}
# What each role sees in the sidebar, by section ("" = no header). Visitors who have not signed in see the patient
# menu. Every other page is still registered, hidden, so a bookmarked link opens it and the page's own role check
# asks the visitor to sign in, instead of Streamlit's "Page not found".
PATIENT_MENU = {
    "": ["pages/0_Home.py", "pages/1_General_Chat.py"],
    "nav_specialists": ["pages/2_RA_Specialist.py", "pages/6_Lung_Cancer.py"],
    "nav_my_health": ["pages/3_Profile.py", "pages/4_My_Results.py", "pages/5_Doctor_Report.py",
                      "pages/6_Appointments.py", "pages/7_Hospitals.py"],
}
MENUS = {
    Role.doctor: {"": ["pages/0_Home.py"],
                  "nav_doctor": ["pages/8_Clinical_AI_Chat.py", "pages/10_My_Appointments.py",
                                 "pages/11_My_Availability.py", "pages/9_Knowledge_Base.py"]},
    Role.admin: {"": ["pages/0_Home.py"], "nav_admin": ["pages/9_Knowledge_Base.py"]},
}

user = current_user()
menu = MENUS.get(user.role if user is not None else None, PATIENT_MENU)
shown = {path for paths in menu.values() for path in paths}


def _page(path: str, visible: bool = True) -> st.Page:
    key, icon = PAGES[path]
    return st.Page(path, title=t(key, lang), icon=icon, default=path == "pages/0_Home.py",
                   visibility="visible" if visible else "hidden")


sections = {(t(header, lang) if header else ""): [_page(p) for p in paths] for header, paths in menu.items()}
sections[""] = sections.get("", []) + [_page(p, visible=False) for p in PAGES if p not in shown]

st.navigation(sections).run()
