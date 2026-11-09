"""Bilingual support: language / dialect detection and UI strings."""
from __future__ import annotations

import re

_ARABIC = re.compile(r"[؀-ۿݐ-ݿࢠ-ࣿ]")
_LATIN = re.compile(r"[A-Za-z]")

# Common Egyptian-Arabic markers (vs. Modern Standard Arabic).
_EGYPTIAN_MARKERS = {
    "ازاي", "إزاي", "ازيك", "عايز", "عايزة", "عاوز", "دلوقتي", "كده", "كدا", "بتاع", "بتاعي", "بتاعتي",
    "مش", "ايه", "إيه", "فين", "امتى", "إمتى", "ليه", "اوي", "أوي", "بقالي", "بيوجعني", "حاسس", "حاسة",
    "شوية", "خالص", "علشان", "عشان", "دي", "ده", "اللي", "مفيش", "عندي",
}


def detect_language(text: str) -> str:
    """Return 'ar-eg', 'ar', or 'en'."""
    arabic = len(_ARABIC.findall(text))
    latin = len(_LATIN.findall(text))
    if arabic == 0 or arabic < latin:
        return "en"
    tokens = set(re.findall(r"[؀-ۿ]+", text))
    hits = len(tokens & _EGYPTIAN_MARKERS)
    return "ar-eg" if hits >= 1 else "ar"


def response_language_instruction(lang: str) -> str:
    if lang == "ar-eg":
        return (
            "Reply in Egyptian Arabic (العامية المصرية), warm and simple. Keep medical terms accurate; "
            "you may add the English term in parentheses for important terms."
        )
    if lang == "ar":
        return "Reply in clear Modern Standard Arabic. Add the English medical term in parentheses where helpful."
    return "Reply in clear, plain English."


def is_rtl(lang: str) -> bool:
    return lang.startswith("ar")


UI: dict[str, dict[str, str]] = {
    "app_title": {"en": "MedAssist", "ar": "ميد أسيست"},
    "login": {"en": "Sign in", "ar": "تسجيل الدخول"},
    "register": {"en": "Create patient account", "ar": "إنشاء حساب مريض"},
    "email": {"en": "Email", "ar": "البريد الإلكتروني"},
    "password": {"en": "Password", "ar": "كلمة المرور"},
    "full_name": {"en": "Full name", "ar": "الاسم الكامل"},
    "logout": {"en": "Sign out", "ar": "تسجيل الخروج"},
    "general_chat": {"en": "General Medical Chat", "ar": "المحادثة الطبية العامة"},
    "ra_chat": {"en": "Rheumatoid Arthritis Specialist", "ar": "أخصائي الروماتويد"},
    "new_chat": {"en": "New consultation", "ar": "استشارة جديدة"},
    "ask": {"en": "Describe your symptoms or ask a question…", "ar": "اوصف الأعراض أو اسأل سؤالك…"},
    "disclaimer": {
        "en": "MedAssist provides general health information, not a diagnosis. Always consult a qualified doctor.",
        "ar": "ميد أسيست يقدم معلومات صحية عامة وليس تشخيصاً. استشر طبيباً مختصاً دائماً.",
    },
    "sources": {"en": "Sources", "ar": "المصادر"},
    "also_stated_by": {"en": "Also stated by", "ar": "ورد أيضًا في"},
    "profile": {"en": "My Profile & History", "ar": "ملفي وتاريخي الطبي"},
    "uploads": {"en": "Medical Documents", "ar": "المستندات الطبية"},
    "report": {"en": "Doctor Visit Report", "ar": "تقرير زيارة الطبيب"},
    "glossary": {"en": "Medical Glossary", "ar": "قاموس المصطلحات الطبية"},
    "hospitals": {"en": "Nearby Hospitals", "ar": "المستشفيات القريبة"},
    "doctor_portal": {"en": "Doctor Portal", "ar": "بوابة الأطباء"},
    "knowledge_base": {"en": "Knowledge Base (Admin)", "ar": "قاعدة المعرفة (المشرف)"},
    "not_authorized": {"en": "You are not authorized to view this page.", "ar": "غير مصرح لك بعرض هذه الصفحة."},
    "please_login": {"en": "Please sign in from the home page.", "ar": "من فضلك سجل الدخول من الصفحة الرئيسية."},
}


def t(key: str, lang: str = "en") -> str:
    base = "ar" if lang.startswith("ar") else "en"
    return UI.get(key, {}).get(base, key)
