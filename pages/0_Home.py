"""Home page: login / registration, then cards for the other pages. Opened through app.py's navigation."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import streamlit as st  # noqa: E402

from medassist.auth import authenticate, register_patient  # noqa: E402
from medassist.db.models import Role  # noqa: E402
from medassist.db.session import session_scope  # noqa: E402
from medassist.i18n import t  # noqa: E402
from medassist.ui import current_user, reset_user_state, setup_page  # noqa: E402

lang = setup_page("app_title")
user = current_user()

if user is None:
    intro, auth = st.columns([1.05, 1], gap="large")
    with intro:
        with st.container(key="welcome-banner"):
            st.subheader(t("welcome_heading", lang), icon=":material/health_and_safety:")
            st.write(t("welcome_subtitle", lang))
        st.caption(t("disclaimer", lang))

    with auth, st.container(border=True):
        login_tab, register_tab = st.tabs([t("login", lang), t("register", lang)])
        with login_tab:
            st.caption(t("login_hint", lang))
            with st.form("login"):
                email = st.text_input(t("email", lang), placeholder="name@example.com")
                pw = st.text_input(t("password", lang), type="password")
                if st.form_submit_button(t("login", lang), type="primary", width="stretch"):
                    with session_scope() as db:
                        signed_in = authenticate(db, email, pw)
                    if signed_in:
                        reset_user_state()  # start clean: nothing from a previous account in this browser
                        st.session_state["user"] = signed_in
                        st.session_state["pending_user_language"] = "ar" if signed_in.language.startswith("ar") else "en"
                        st.rerun()
                    st.error("Invalid credentials / بيانات غير صحيحة")

        with register_tab:
            st.caption(t("register_hint", lang))
            with st.form("register"):
                name = st.text_input(t("full_name", lang))
                email = st.text_input(t("email", lang), key="reg_email", placeholder="name@example.com")
                pw = st.text_input(t("password", lang), type="password", key="reg_pw")
                pref = st.selectbox(t("preferred_language", lang), ["en", "ar"])
                if st.form_submit_button(t("register", lang), type="primary", width="stretch"):
                    if len(pw) < 8 or not name or "@" not in email:
                        st.error("Name, valid email and a password of 8+ characters are required.")
                    else:
                        try:
                            with session_scope() as db:
                                patient = register_patient(db, email, pw, name, pref)
                                code = patient.patient_code
                            st.success(f"Account created. Your patient ID: **{code}** — please sign in.")
                        except ValueError as exc:
                            st.error(str(exc))
    st.stop()

st.header(t("welcome_back", lang).format(name=user.full_name), icon=":material/waving_hand:")
st.caption(t("home_hint", lang))
st.caption(t("disclaimer", lang))

if user.role == Role.patient:
    cards = [
        ("pages/1_General_Chat.py", "general_chat", "home_general_desc", ":material/chat:"),
        ("pages/2_RA_Specialist.py", "ra_chat", "home_ra_desc", ":material/medical_information:"),
        ("pages/6_Lung_Cancer.py", "lung_chat", "home_lung_desc", ":material/pulmonology:"),
        ("pages/3_Profile.py", "profile", "home_profile_desc", ":material/person:"),
        ("pages/4_My_Results.py", "results", "home_results_desc", ":material/monitoring:"),
        ("pages/5_Doctor_Report.py", "report", "home_report_desc", ":material/description:"),
        ("pages/7_Hospitals.py", "hospitals", "home_hospitals_desc", ":material/local_hospital:"),
    ]
else:
    cards = []
    if user.role == Role.admin:
        cards.append(("pages/9_Knowledge_Base.py", "knowledge_base", "home_kb_desc", ":material/library_books:"))
    elif user.role == Role.doctor:
        st.info("لا توجد صفحات للأطباء في هذا الإصدار من MedAssist." if lang == "ar"
                else "There are no doctor pages in this version of MedAssist.")

for start in range(0, len(cards), 3):
    items = cards[start:start + 3]
    row = st.columns(len(items), gap="medium")
    for column, (page, label_key, desc_key, icon) in zip(row, items):
        with column, st.container(border=True):
            st.subheader(t(label_key, lang), icon=icon)
            st.caption(t(desc_key, lang))
            st.page_link(page, label=t("open_page", lang), icon=":material/arrow_forward:")
