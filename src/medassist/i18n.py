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
    "welcome_heading": {"en": "Health guidance, made clearer", "ar": "إرشاد صحي أوضح وأسهل"},
    "welcome_subtitle": {
        "en": "Ask a health question, prepare for a doctor visit, or keep your records together.",
        "ar": "اسأل عن صحتك، واستعد لزيارة الطبيب، واحتفظ بسجلاتك في مكان واحد.",
    },
    "welcome_back": {"en": "Welcome back, {name}", "ar": "أهلًا بعودتك، {name}"},
    "home_hint": {"en": "Choose where you’d like to start.", "ar": "اختر من أين تود أن تبدأ."},
    "open_page": {"en": "Open", "ar": "افتح"},
    "home_general_desc": {
        "en": "Ask general health questions and explore reliable sources.",
        "ar": "اسأل أسئلة صحية عامة واطّلع على مصادر موثوقة.",
    },
    "home_ra_desc": {
        "en": "Discuss rheumatoid arthritis symptoms, treatment, and care.",
        "ar": "ناقش أعراض الروماتويد وعلاجه والرعاية المرتبطة به.",
    },
    "home_profile_desc": {
        "en": "Review your health details, history, and saved information.",
        "ar": "راجع بياناتك الصحية وتاريخك والمعلومات المحفوظة.",
    },
    "home_report_desc": {
        "en": "Prepare a concise summary to take to your next appointment.",
        "ar": "جهّز ملخصًا موجزًا لموعدك الطبي القادم.",
    },
    "home_hospitals_desc": {
        "en": "Find nearby hospitals and emergency facilities.",
        "ar": "ابحث عن المستشفيات ومرافق الطوارئ القريبة.",
    },
    "home_doctor_desc": {
        "en": "Review assigned patient records and consultations.",
        "ar": "راجع سجلات المرضى المعيّنين والاستشارات.",
    },
    "home_kb_desc": {
        "en": "Manage trusted knowledge sources and review updates.",
        "ar": "أدر مصادر المعرفة الموثوقة وراجع التحديثات.",
    },
    "login_hint": {
        "en": "Sign in to continue to your private care space.",
        "ar": "سجّل الدخول للمتابعة إلى مساحتك الصحية الخاصة.",
    },
    "register_hint": {
        "en": "Create a patient account to save your chats and health records.",
        "ar": "أنشئ حساب مريض لحفظ محادثاتك وسجلاتك الصحية.",
    },
    "language": {"en": "Language", "ar": "اللغة"},
    "preferred_language": {"en": "Preferred language", "ar": "اللغة المفضلة"},
    "login": {"en": "Sign in", "ar": "تسجيل الدخول"},
    "register": {"en": "Create patient account", "ar": "إنشاء حساب مريض"},
    "email": {"en": "Email", "ar": "البريد الإلكتروني"},
    "password": {"en": "Password", "ar": "كلمة المرور"},
    "full_name": {"en": "Full name", "ar": "الاسم الكامل"},
    "logout": {"en": "Sign out", "ar": "تسجيل الخروج"},
    "general_chat": {"en": "General Medical Chat", "ar": "المحادثة الطبية العامة"},
    "ra_chat": {"en": "Rheumatoid Arthritis Specialist", "ar": "أخصائي الروماتويد"},
    "new_chat": {"en": "New consultation", "ar": "استشارة جديدة"},
    "chat_history": {"en": "Recent conversations", "ar": "المحادثات الأخيرة"},
    "ask": {"en": "Describe your symptoms or ask a question…", "ar": "اوصف الأعراض أو اسأل سؤالك…"},
    "joint_map": {"en": "Joint symptom map", "ar": "خريطة أعراض المفاصل"},
    "joint_map_help": {
        "en": "Choose a finding, then click the matching joint on the body, hands, or feet diagrams. Click again to unmark it.",
        "ar": "اختر العرض ثم اضغط على المفصل المناسب في رسم الجسم أو اليدين أو القدمين. اضغط مرة أخرى لإلغاء التحديد.",
    },
    "joint_map_mark_as": {"en": "Mark joints as", "ar": "حدّد المفصل على أنه"},
    "joint_tender": {"en": "Tender / painful", "ar": "مؤلم عند اللمس / مؤلم"},
    "joint_swollen": {"en": "Swollen", "ar": "متورم"},
    "joint_map_legend": {
        "en": "Blue = tender, orange = swollen, purple = both. Select each finding separately to mark both.",
        "ar": "الأزرق = مؤلم، البرتقالي = متورم، البنفسجي = كلاهما. اختر كل عرض على حدة لتحديد الاثنين.",
    },
    "joint_map_clear": {"en": "Clear joint marks", "ar": "مسح تحديد المفاصل"},
    "joint_map_empty": {"en": "No joints marked yet.", "ar": "لم يتم تحديد أي مفصل بعد."},
    "joint_map_notice": {
        "en": "This records your reported symptoms only. It is not a clinician's joint examination and does not calculate an ACR/EULAR score or diagnose RA.",
        "ar": "هذه الخريطة تسجل الأعراض التي تبلغ عنها فقط. ليست فحصًا سريريًا للمفاصل ولا تحسب درجة ACR/EULAR ولا تشخّص الروماتويد.",
    },
    "joint_map_attached": {
        "en": "Joint map findings will be included with this message.",
        "ar": "ستُرفق نتائج خريطة المفاصل بهذه الرسالة.",
    },
    "upload_type": {"en": "Document type", "ar": "نوع المستند"},
    "upload_file": {"en": "Choose a file", "ar": "اختر ملفًا"},
    "upload_submit": {"en": "Upload and process", "ar": "رفع ومعالجة"},
    "upload_too_large": {"en": "File too large (maximum {max_mb} MB).", "ar": "حجم الملف كبير جدًا (الحد الأقصى {max_mb} ميجابايت)."},
    "upload_processing": {"en": "Processing document…", "ar": "جارٍ معالجة المستند…"},
    "upload_patient_missing": {"en": "Patient record not found; the document was not saved.", "ar": "لم يتم العثور على سجل المريض؛ لم يتم حفظ المستند."},
    "upload_success": {"en": "Uploaded {filename} to your patient record.", "ar": "تم رفع {filename} إلى سجل المريض الخاص بك."},
    "uploaded_documents": {"en": "Previously uploaded documents", "ar": "المستندات التي تم رفعها سابقًا"},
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
