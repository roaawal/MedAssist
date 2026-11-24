"""MedAssist – Streamlit entry point (patient/doctor login and home)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import streamlit as st  # noqa: E402

from medassist.auth import authenticate, register_doctor, register_patient  # noqa: E402
from medassist.db.models import Role  # noqa: E402
from medassist.db.session import session_scope  # noqa: E402
from medassist.i18n import t  # noqa: E402
from medassist.ui import current_user, reset_user_state, setup_page  # noqa: E402

lang = setup_page("app_title")
user = current_user()


def _sign_in(email: str, password: str, expected_role: Role) -> None:
    """Authenticate and enforce the role selected on the login screen."""
    with session_scope() as db:
        signed_in = authenticate(db, email, password)
    if not signed_in or signed_in.role != expected_role:
        st.error("Invalid credentials or account type. / بيانات الدخول أو نوع الحساب غير صحيح")
        return
    reset_user_state()
    st.session_state["user"] = signed_in
    st.session_state["pending_user_language"] = "ar" if signed_in.language.startswith("ar") else "en"
    st.rerun()


if user is None:
    intro, auth = st.columns([1.05, 1], gap="large")
    with intro:
        with st.container(key="welcome-banner"):
            st.subheader(t("welcome_heading", lang), icon=":material/health_and_safety:")
            st.write(t("welcome_subtitle", lang))
        st.caption(t("disclaimer", lang))

    with auth, st.container(border=True):
        patient_tab, doctor_tab, register_tab = st.tabs([
            "Patient Login / دخول المريض",
            "Doctor Login / دخول الطبيب",
            "Create an account / إنشاء حساب",
        ])
        with patient_tab:
            st.caption("Sign in to your patient account.")
            with st.form("patient_login"):
                email = st.text_input(t("email", lang), key="patient_login_email", placeholder="name@example.com")
                pw = st.text_input(t("password", lang), type="password", key="patient_login_pw")
                if st.form_submit_button("Patient Login", type="primary", width="stretch"):
                    _sign_in(email, pw, Role.patient)

        with doctor_tab:
            st.caption("Sign in to your doctor account. New doctors can create an account from Registration.")
            with st.form("doctor_login"):
                email = st.text_input(t("email", lang), key="doctor_login_email", placeholder="doctor@clinic.com")
                pw = st.text_input(t("password", lang), type="password", key="doctor_login_pw")
                if st.form_submit_button("Login as Doctor", type="primary", width="stretch"):
                    _sign_in(email, pw, Role.doctor)

        with register_tab:
            st.caption("Create a patient or doctor account. / إنشاء حساب مريض أو طبيب")
            # Keep the account-type selector outside st.form so changing it
            # reruns the page and immediately displays the correct fields.
            account_type = st.radio(
                "Create account as / إنشاء حساب كـ",
                ["Patient / مريض", "Doctor / طبيب"],
                horizontal=True,
                key="registration_account_type",
            )
            is_doctor_registration = account_type.startswith("Doctor")

            with st.form("register"):
                name = st.text_input(t("full_name", lang))
                email = st.text_input(t("email", lang), key="reg_email", placeholder="name@example.com")

                specialty = ""
                license_number = ""
                if is_doctor_registration:
                    specialty = st.text_input(
                        "Medical specialty / التخصص الطبي",
                        placeholder="e.g. Rheumatology",
                    )
                    license_number = st.text_input(
                        "Medical license number / رقم ترخيص مزاولة المهنة",
                        placeholder="Enter your professional license ID",
                    )
                   
                pw = st.text_input(t("password", lang), type="password", key="reg_pw")
                pref = "en"
                if not is_doctor_registration:
                    pref = st.selectbox(t("preferred_language", lang), ["en", "ar"])

                submit_label = (
                    "Create doctor account / إنشاء حساب طبيب"
                    if is_doctor_registration
                    else "Create patient account / إنشاء حساب مريض"
                )
                if st.form_submit_button(submit_label, type="primary", width="stretch"):
                    if len(pw) < 8 or not name.strip() or "@" not in email:
                        st.error("Name, valid email and a password of 8+ characters are required.")
                    elif is_doctor_registration and not specialty.strip():
                        st.error("Please enter your medical specialty.")
                    else:
                        try:
                            with session_scope() as db:
                                if is_doctor_registration:
                                    doctor = register_doctor(
                                        db, email, pw, name.strip(), specialty.strip()
                                    )
                                    doctor.license_number = license_number.strip() or None
                                    success_message = (
                                        "Doctor account created successfully. You can now sign in "
                                        "using Doctor Login. Patient-record access is granted after "
                                        "an appointment is confirmed or by an administrator."
                                    )
                                else:
                                    patient = register_patient(db, email, pw, name.strip(), pref)
                                    success_message = (
                                        f"Account created. Your patient ID: **{patient.patient_code}** — "
                                        "please sign in."
                                    )
                            st.success(success_message)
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
        ("pages/3_Profile.py", "profile", "home_profile_desc", ":material/person:"),
        ("pages/4_My_Results.py", "results", "home_results_desc", ":material/monitoring:"),
        ("pages/5_Doctor_Report.py", "report", "home_report_desc", ":material/description:"),
        ("pages/7_Hospitals.py", "hospitals", "home_hospitals_desc", ":material/local_hospital:"),
        ("pages/6_Appointments.py", "appointments", "appointments_desc", ":material/calendar_month:"),
    ]
else:
    cards = []
    if user.role == Role.admin:
        cards.append(("pages/9_Knowledge_Base.py", "knowledge_base", "home_kb_desc", ":material/library_books:"))
    elif user.role == Role.doctor:
        cards.extend([
            ("pages/8_Clinical_AI_Chat.py", "doctor_clinical_chat", "doctor_clinical_chat_desc", ":material/chat:"),
            ("pages/9_Knowledge_Base.py", "knowledge_base", "home_kb_desc", ":material/library_books:"),
            ("pages/10_My_Appointments.py", "doctor_appointments", "doctor_appointments_desc", ":material/calendar_month:"),
            ("pages/11_My_Availability.py", "doctor_availability", "doctor_availability_desc", ":material/schedule:"),
        ])

for start in range(0, len(cards), 3):
    items = cards[start:start + 3]
    row = st.columns(len(items), gap="medium")
    for column, (page, label_key, desc_key, icon) in zip(row, items):
        with column, st.container(border=True):
            st.subheader(t(label_key, lang), icon=icon)
            st.caption(t(desc_key, lang))
            st.page_link(page, label=t("open_page", lang), icon=":material/arrow_forward:")
