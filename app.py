"""MedAssist – Streamlit entry point (login / registration / home).

Run:  streamlit run app.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import streamlit as st  # noqa: E402

from medassist.auth import authenticate, register_patient  # noqa: E402
from medassist.db.models import Role  # noqa: E402
from medassist.db.session import session_scope  # noqa: E402
from medassist.i18n import t  # noqa: E402
from medassist.ui import current_user, reset_user_state, setup_page  # noqa: E402

lang = setup_page("app_title")
user = current_user()

if user is None:
    login_tab, register_tab = st.tabs([t("login", lang), t("register", lang)])
    with login_tab, st.form("login"):
        email = st.text_input(t("email", lang))
        pw = st.text_input(t("password", lang), type="password")
        if st.form_submit_button(t("login", lang)):
            with session_scope() as db:
                u = authenticate(db, email, pw)
            if u:
                reset_user_state()  # start clean: nothing from a previous account in this browser
                st.session_state["user"] = u
                st.session_state["ui_lang"] = "ar" if u.language.startswith("ar") else "en"
                st.rerun()
            st.error("Invalid credentials / بيانات غير صحيحة")
    with register_tab, st.form("register"):
        name = st.text_input(t("full_name", lang))
        email = st.text_input(t("email", lang), key="reg_email")
        pw = st.text_input(t("password", lang), type="password", key="reg_pw")
        pref = st.selectbox("Preferred language", ["en", "ar"])
        if st.form_submit_button(t("register", lang)):
            if len(pw) < 8 or not name or "@" not in email:
                st.error("Name, valid email and a password of 8+ characters are required.")
            else:
                try:
                    with session_scope() as db:
                        p = register_patient(db, email, pw, name, pref)
                        code = p.patient_code
                    st.success(f"Account created. Your patient ID: **{code}** — please sign in.")
                except ValueError as e:
                    st.error(str(e))
    st.stop()

st.caption(t("disclaimer", lang))
if user.role == Role.patient:
    cols = st.columns(3)
    links = [
        ("pages/1_General_Chat.py", "general_chat", "💬"), ("pages/2_RA_Specialist.py", "ra_chat", "🦴"),
        ("pages/3_Profile.py", "profile", "📋"), ("pages/4_Documents.py", "uploads", "📁"),
        ("pages/5_Doctor_Report.py", "report", "📝"), ("pages/6_Glossary.py", "glossary", "📖"),
        ("pages/7_Hospitals.py", "hospitals", "🏥"),
    ]
    for i, (page, key, icon) in enumerate(links):
        with cols[i % 3]:
            st.page_link(page, label=t(key, lang), icon=icon)
else:
    if user.role == Role.admin:
        st.page_link("pages/9_Knowledge_Base.py", label=t("knowledge_base", lang), icon="🗂️")
    st.page_link("pages/8_Doctor_Portal.py", label=t("doctor_portal", lang), icon="🩺")
    st.page_link("pages/6_Glossary.py", label=t("glossary", lang), icon="📖")
