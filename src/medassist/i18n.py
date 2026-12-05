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
    # sidebar navigation (app.py)
    "nav_home": {"en": "Home", "ar": "الرئيسية"},
    "nav_general": {"en": "General Chat", "ar": "المحادثة العامة"},
    "nav_specialists": {"en": "Specialist chats", "ar": "المحادثات المتخصصة"},
    "nav_ra": {"en": "Rheumatoid Arthritis", "ar": "الروماتويد"},
    "nav_lung": {"en": "Lung Cancer", "ar": "سرطان الرئة"},
    "nav_my_health": {"en": "My health", "ar": "صحتي"},
    "nav_profile": {"en": "Profile", "ar": "ملفي"},
    "nav_results": {"en": "My Results", "ar": "نتائجي"},
    "nav_report": {"en": "Doctor Report", "ar": "تقرير الطبيب"},
    "nav_hospitals": {"en": "Hospitals", "ar": "المستشفيات"},
    "nav_admin": {"en": "Admin", "ar": "الإدارة"},
    "nav_doctor": {"en": "Doctor", "ar": "الطبيب"},
    "nav_kb": {"en": "Knowledge Base", "ar": "قاعدة المعرفة"},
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
    "appointments": {"en": "Appointments", "ar": "المواعيد الطبية"},
    "appointments_desc": {"en": "Book and manage doctor appointments.", "ar": "احجز مواعيد الأطباء وتابعها."},
    "doctor_portal_desc": {"en": "Search assigned patients and manage appointments.", "ar": "ابحث عن المرضى المعيّنين وأدر المواعيد."},
    "doctor_clinical_chat": {"en": "Clinical AI Chat", "ar": "المحادثة الطبية الذكية"},
    "doctor_clinical_chat_desc": {
        "en": "Ask about authorized patient cases, documents, reports, and medical evidence.",
        "ar": "اسأل عن حالات المرضى المصرح لك بها ومستنداتهم وتقاريرهم والأدلة الطبية.",
    },
    "doctor_appointments": {"en": "My Appointments", "ar": "مواعيدي"},
    "doctor_appointments_desc": {
        "en": "Review and manage appointments for your patients.",
        "ar": "راجع مواعيد مرضاك وأدرها.",
    },
    "doctor_availability": {"en": "My Availability", "ar": "مواعيد تواجدي"},
    "doctor_availability_desc": {
        "en": "Manage your weekly working hours, booking slots, and time off.",
        "ar": "أدر ساعات العمل الأسبوعية ومواعيد الحجز والإجازات.",
    },
    "home_lung_desc": {
        "en": "Lung cancer tests, reports, treatment and side effects, explained.",
        "ar": "شرح فحوصات سرطان الرئة وتقاريره وعلاجه وأعراضه الجانبية.",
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
    "lung_chat": {"en": "Lung Cancer Specialist", "ar": "أخصائي أورام الرئة"},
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
    "joint_both": {"en": "Both", "ar": "الاثنين معًا"},
    "joint_map_legend": {
        "en": "Blue = tender, orange = swollen, purple = both. Choose \"Both\" to mark a joint that is painful and swollen.",
        "ar": "الأزرق = مؤلم، البرتقالي = متورم، البنفسجي = الاثنين معًا. اختر \"الاثنين معًا\" لتحديد مفصل مؤلم ومتورم.",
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
    "claims_all_supported": {"en": "All {n} cited statements were checked and found in their sources.", "ar": "تم التحقق من {n} معلومة مستندة إلى مصادر، ووُجدت كلها في مصادرها."},
    "claims_some_unsupported": {"en": "{n} of {total} cited statements could not be fully matched to their source", "ar": "{n} من {total} معلومة لم يمكن مطابقتها بالكامل مع مصدرها"},
    "claims_unsupported_help": {"en": "An automatic check could not find these statements in the source they cite. Treat them with care and ask your doctor before relying on them.", "ar": "لم يجد الفحص التلقائي هذه المعلومات في المصدر المذكور. تعامل معها بحذر واسأل طبيبك قبل الاعتماد عليها."},
    "claim_partial": {"en": "only partly in the source", "ar": "موجودة جزئيًا فقط في المصدر"},
    "claim_unsupported": {"en": "not found in the source", "ar": "غير موجودة في المصدر"},
    "labs_check_values": {"en": "Creatinine and eGFR don't fit together. One was probably misread (a digit, decimal point or unit). Please compare both with the paper report before confirming.", "ar": "قيمتا الكرياتينين ومعدل الترشيح الكبيبي (eGFR) لا تتوافقان. على الأرجح قُرئت إحداهما بشكل خاطئ (رقم أو فاصلة عشرية أو وحدة). يرجى مقارنتهما بالتقرير الورقي قبل التأكيد."},
    "upload_storage_failed": {"en": "The file could not be stored, so nothing was saved. Please try again later.", "ar": "تعذّر حفظ الملف، لذلك لم يُحفظ أي شيء. يرجى المحاولة لاحقًا."},
    "upload_success": {"en": "Uploaded {filename} to your patient record.", "ar": "تم رفع {filename} إلى سجل المريض الخاص بك."},
    "uploaded_documents": {"en": "Previously uploaded documents", "ar": "المستندات التي تم رفعها سابقًا"},
    "upload_auto": {"en": "Detect automatically", "ar": "تحديد تلقائي"},
    "kind_lab_report": {"en": "Lab report", "ar": "تقرير تحاليل"},
    "kind_radiology_report": {"en": "Written radiology report", "ar": "تقرير أشعة مكتوب"},
    "kind_scan_image": {"en": "Scan image (X-ray, MRI, DICOM)", "ar": "صورة أشعة (X-ray أو رنين أو DICOM)"},
    "kind_medical_document": {"en": "Other medical document", "ar": "مستند طبي آخر"},
    "kind_xray": {"en": "X-ray", "ar": "أشعة سينية"},
    "kind_mri": {"en": "MRI", "ar": "رنين مغناطيسي"},
    "kind_ultrasound": {"en": "Ultrasound", "ar": "موجات صوتية"},
    "kind_other": {"en": "Other", "ar": "أخرى"},
    "doc_scan_note": {
        "en": "MedAssist does not read scan images. Your doctor can view it here. For it to count in your RA "
              "summary, upload the written report from the radiologist.",
        "ar": "ميد أسيست لا يقرأ صور الأشعة. يمكن لطبيبك رؤيتها هنا. لكي تُحتسب في ملخص الروماتويد، ارفع التقرير "
              "المكتوب من طبيب الأشعة.",
    },
    "doc_not_used": {"en": "Stored and readable. Not used for the RA summary.",
                     "ar": "تم الحفظ ويمكن قراءته. لا يُستخدم في ملخص الروماتويد."},
    "doc_no_text": {"en": "No readable text was found in this file.", "ar": "لم يتم العثور على نص مقروء في هذا الملف."},
    "doc_findings": {"en": "Findings in the report", "ar": "النتائج المذكورة في التقرير"},
    "finding_present": {"en": "mentioned", "ar": "مذكور"},
    "finding_absent": {"en": "report says not present", "ar": "التقرير يذكر عدم وجوده"},
    "labs_confirm_title": {"en": "Please check the values read from {filename}",
                           "ar": "يرجى مراجعة القيم المقروءة من {filename}"},
    "labs_confirm_help": {
        "en": "Correct anything that was read wrongly, delete rows that are not results, then confirm. Only "
              "confirmed values are used in your answers and reports.",
        "ar": "صحح أي قيمة قُرئت خطأ، واحذف الصفوف التي ليست نتائج، ثم أكّد. تُستخدم القيم المؤكدة فقط في الإجابات "
              "والتقارير.",
    },
    "labs_confirm": {"en": "Confirm values", "ar": "تأكيد القيم"},
    "labs_confirmed": {"en": "Saved {n} confirmed values.", "ar": "تم حفظ {n} من القيم المؤكدة."},
    "col_test": {"en": "Test", "ar": "التحليل"},
    "col_value": {"en": "Value", "ar": "القيمة"},
    "col_unit": {"en": "Unit", "ar": "الوحدة"},
    "col_range": {"en": "Normal range", "ar": "المعدل الطبيعي"},
    "col_date": {"en": "Date", "ar": "التاريخ"},
    "col_flag": {"en": "Result", "ar": "النتيجة"},
    "flag_high": {"en": "high / positive", "ar": "مرتفع / إيجابي"},
    "flag_low": {"en": "low", "ar": "منخفض"},
    "flag_normal": {"en": "normal / negative", "ar": "طبيعي / سلبي"},
    "flag_unknown": {"en": "unclear", "ar": "غير واضح"},
    "evidence_title": {"en": "What your information shows", "ar": "ما توضحه معلوماتك"},
    "evidence_toward": {"en": "Points toward rheumatoid arthritis", "ar": "يشير إلى التهاب المفاصل الروماتويدي"},
    "evidence_against": {"en": "Points away from it", "ar": "يشير بعيدًا عنه"},
    "evidence_missing": {"en": "Still missing", "ar": "معلومات ناقصة"},
    "evidence_none": {"en": "Nothing yet", "ar": "لا شيء بعد"},
    "evidence_note": {
        "en": "This is a list of facts from your results and answers, not a diagnosis. Only a rheumatologist can "
              "tell whether you have rheumatoid arthritis.",
        "ar": "هذه قائمة بحقائق من نتائجك وإجاباتك، وليست تشخيصًا. طبيب الروماتيزم وحده يستطيع تحديد ما إذا كنت "
              "مصابًا بالتهاب المفاصل الروماتويدي.",
    },
    "results": {"en": "My Results", "ar": "نتائجي"},
    "home_results_desc": {"en": "Your confirmed lab values over time and what they show.",
                          "ar": "قيم تحاليلك المؤكدة عبر الوقت وما توضحه."},
    "results_empty": {"en": "No confirmed lab values yet. Upload a lab report in the RA chat.",
                      "ar": "لا توجد قيم تحاليل مؤكدة بعد. ارفع تقرير تحاليل في محادثة الروماتويد."},
    "group_ra_antibodies": {"en": "RA antibodies", "ar": "أجسام مضادة للروماتويد"},
    "group_inflammation": {"en": "Inflammation", "ar": "الالتهاب"},
    "group_liver": {"en": "Liver (medicine monitoring)", "ar": "الكبد (متابعة الأدوية)"},
    "group_kidney": {"en": "Kidney (medicine monitoring)", "ar": "الكلى (متابعة الأدوية)"},
    "group_blood_count": {"en": "Blood count (medicine monitoring)", "ar": "صورة الدم (متابعة الأدوية)"},
    "group_other": {"en": "Other tests", "ar": "تحاليل أخرى"},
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
    "hospitals_intro": {
        "en": "Search for hospitals around a city or area. Results are sorted by distance and include available contact details.",
        "ar": "ابحث عن المستشفيات حول مدينة أو منطقة. تُرتب النتائج حسب المسافة وتعرض بيانات التواصل المتاحة.",
    },
    "hospitals_emergency_warning": {
        "en": "If this is an emergency, call 123 in Egypt or your local emergency number.",
        "ar": "في حالات الطوارئ، اتصل برقم 123 في مصر أو برقم الطوارئ المحلي.",
    },
    "emergency_find_hospital_hint": {
        "en": "Need to get to an emergency department? Find the nearest hospital to you.",
        "ar": "محتاج تروح الطوارئ؟ اعرف أقرب مستشفى ليك.",
    },
    "emergency_find_hospital": {"en": "Find the nearest hospital", "ar": "اعرف أقرب مستشفى"},
    "handoff_hint": {
        "en": "Continue in the Rheumatoid Arthritis Specialist chat. What you described here is carried over.",
        "ar": "كمّل في محادثة أخصائي الروماتويد. اللي وصفته هنا هيتنقل معاك.",
    },
    "handoff_continue": {"en": "Continue in the RA chat", "ar": "كمّل في محادثة الروماتويد"},
    "handoff_title": {"en": "From the General chat", "ar": "من المحادثة العامة"},
    "hospitals_use_my_location": {"en": "Use my current location", "ar": "استخدم موقعي الحالي"},
    "hospitals_locating": {"en": "Waiting for location access…", "ar": "في انتظار السماح بالوصول للموقع…"},
    "hospitals_my_location": {"en": "your current location", "ar": "موقعك الحالي"},
    "hospitals_location_denied": {
        "en": "Location access was blocked. Allow it from the lock icon in the address bar, or type a city or area below.",
        "ar": "تم منع الوصول للموقع. اسمح به من أيقونة القفل في شريط العنوان، أو اكتب المدينة أو المنطقة بالأسفل.",
    },
    "hospitals_location_unavailable": {
        "en": "Your location couldn't be found. Type a city or area below instead.",
        "ar": "تعذّر تحديد موقعك. اكتب المدينة أو المنطقة بالأسفل بدلاً من ذلك.",
    },
    "hospitals_location": {"en": "City or area", "ar": "المدينة أو المنطقة"},
    "hospitals_location_placeholder": {"en": "e.g. Nasr City, Cairo", "ar": "مثال: مدينة نصر، القاهرة"},
    "hospitals_radius": {"en": "Search radius (km)", "ar": "نطاق البحث (كم)"},
    "hospitals_search": {"en": "Find hospitals", "ar": "ابحث عن المستشفيات"},
    "hospitals_loading": {"en": "Searching Azure Maps…", "ar": "جارٍ البحث في خرائط Azure…"},
    "hospitals_location_required": {"en": "Enter a city or area to search.", "ar": "أدخل مدينة أو منطقة للبحث."},
    "hospitals_search_area": {"en": "Search area", "ar": "منطقة البحث"},
    "hospital_marker": {"en": "Hospital", "ar": "مستشفى"},
    "hospitals_not_found": {"en": "That place could not be found. Try a nearby city or a more specific area.", "ar": "لم نتمكن من العثور على هذا المكان. جرّب مدينة قريبة أو منطقة أكثر تحديدًا."},
    "hospitals_results": {"en": "Found {count} hospitals within {radius} km of {place}.", "ar": "تم العثور على {count} مستشفى ضمن {radius} كم من {place}."},
    "hospitals_no_results": {"en": "No hospitals were found in this radius. Try a larger search radius.", "ar": "لم يتم العثور على مستشفيات ضمن هذا النطاق. جرّب توسيع نطاق البحث."},
    "hospitals_sort": {"en": "Sort results by", "ar": "ترتيب النتائج حسب"},
    "hospitals_nearest": {"en": "Nearest first", "ar": "الأقرب أولًا"},
    "hospitals_name_sort": {"en": "Name", "ar": "الاسم"},
    "hospitals_filter": {"en": "Filter hospitals", "ar": "تصفية المستشفيات"},
    "hospitals_filter_placeholder": {"en": "Hospital name or address", "ar": "اسم المستشفى أو العنوان"},
    "hospitals_phone": {"en": "Call", "ar": "اتصل"},
    "hospitals_web_searching": {"en": "Finding missing contact details…", "ar": "جارٍ العثور على بيانات الاتصال الناقصة…"},
    "hospitals_web_search_unconfigured": {"en": "Web search is unavailable. Configure TAVILY_API_KEY to enable it.", "ar": "البحث على الويب غير متاح. أضف TAVILY_API_KEY لتفعيله."},
    "hospitals_web_search_empty": {"en": "No web results found. Try searching the hospital name online.", "ar": "لم يتم العثور على نتائج ويب. جرّب البحث عن اسم المستشفى عبر الإنترنت."},
    "hospitals_phone_candidates": {"en": "Possible phone number (check source)", "ar": "رقم هاتف محتمل (تحقق من المصدر)"},
    "hospitals_contact_source": {"en": "Contact details found on the web; verify before calling.", "ar": "تم العثور على بيانات الاتصال على الويب؛ تحقق منها قبل الاتصال."},
    "hospitals_open_source": {"en": "Verify source", "ar": "تحقق من المصدر"},
    "hospitals_address": {"en": "Address not available", "ar": "العنوان غير متاح"},
    "hospitals_emergency_service": {"en": "Emergency services listed", "ar": "خدمات الطوارئ مدرجة"},
    "hospitals_map_alt": {"en": "Map showing the searched area and nearby hospitals", "ar": "خريطة توضح المنطقة التي تم البحث فيها والمستشفيات القريبة"},
    "doctor_portal": {"en": "Doctor Portal", "ar": "بوابة الأطباء"},
    "knowledge_base": {"en": "Knowledge Base (Admin)", "ar": "قاعدة المعرفة (المشرف)"},
    "not_authorized": {"en": "You are not authorized to view this page.", "ar": "غير مصرح لك بعرض هذه الصفحة."},
    "please_login": {"en": "Please sign in from the home page.", "ar": "من فضلك سجل الدخول من الصفحة الرئيسية."},
}


def t(key: str, lang: str = "en") -> str:
    base = "ar" if lang.startswith("ar") else "en"
    return UI.get(key, {}).get(base, key)
