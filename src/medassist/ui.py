"""Shared Streamlit helpers: session, language/RTL, role guards, chat renderer."""
from __future__ import annotations

import hashlib
import logging
import re
import zlib

import streamlit as st

from medassist.auth import CurrentUser
from medassist.db.models import ChatType, Conversation, Role
from medassist.db.session import init_db
from medassist.i18n import is_rtl, t


@st.cache_resource(show_spinner=False)
def _init_telemetry_once() -> bool:
    from medassist.observability import init_telemetry

    return init_telemetry("web")  # once per Streamlit process; no-op without APPLICATIONINSIGHTS_CONNECTION_STRING


@st.cache_resource(show_spinner=False)
def _init_db_once() -> bool:
    init_db()  # not cached when it raises, so the next page load tries again
    return True


def _require_database() -> None:
    """Stop the page with a clear message instead of hanging when the database is unreachable."""
    try:
        _init_db_once()
    except Exception as exc:  # psycopg/SQLAlchemy connection errors
        st.error("The database is not reachable, so MedAssist can't load. Start it with "
                 "`docker compose up -d db` and check that DATABASE_URL in .env uses the same port "
                 "as docker-compose.yml, then refresh this page.")
        st.caption(f"{type(exc).__name__}: {str(exc).splitlines()[0][:200]}")
        st.stop()


def setup_page(title_key: str) -> str:
    """Common page setup. Returns UI language ('en' | 'ar')."""
    # set_page_config must be the very first Streamlit command on the page.
    st.set_page_config(page_title=t(title_key, "en"), page_icon="🩺", layout="wide")
    _init_telemetry_once()
    _require_database()
    lang = st.session_state.setdefault("ui_lang", "en")
    pending_lang = st.session_state.pop("pending_user_language", None)
    if pending_lang in {"en", "ar"}:
        lang = pending_lang
        st.session_state["ui_lang"] = lang
    # "ui_lang" is the one record of the language. The switch is set from it on every page, because Streamlit forgets
    # a widget's value when the patient moves to another page; a click is copied back by the callback, which runs
    # before the page (and app.py's navigation) is drawn.
    st.session_state["ui_language_choice"] = "English" if lang == "en" else "العربية"

    def _language_picked() -> None:
        choice = st.session_state.get("ui_language_choice")
        if choice in ("English", "العربية"):  # anything else (e.g. no selection) keeps the current language
            st.session_state["ui_lang"] = "en" if choice == "English" else "ar"

    with st.sidebar:
        st.markdown("### :material/health_and_safety: MedAssist")
        st.segmented_control(
            t("language", lang), ["English", "العربية"],
            key="ui_language_choice", label_visibility="collapsed",
            required=True,  # clicking the selected option again must not clear it
            on_change=_language_picked,
        )
        st.caption(t("welcome_subtitle", lang))
        user = current_user()
        if user:
            st.caption(f":material/person: {user.full_name} · {user.role.value}")
            if st.button(t("logout", lang), icon=":material/logout:", width="stretch"):
                reset_user_state()
                st.rerun()
    _apply_visual_style(lang)
    page_icons = {
        "app_title": ":material/health_and_safety:",
        "general_chat": ":material/chat:",
        "ra_chat": ":material/medical_information:",
        "lung_chat": ":material/pulmonology:",
        "profile": ":material/person:",
        "report": ":material/description:",
        "hospitals": ":material/local_hospital:",
        "doctor_portal": ":material/clinical_notes:",
        "knowledge_base": ":material/library_books:",
    }
    st.title(t(title_key, lang), icon=page_icons.get(title_key))
    return lang


def _apply_visual_style(lang: str) -> None:
    """Add app styling and language-aware direction without forcing English chat into RTL."""
    is_arabic_ui = is_rtl(lang)
    direction = "direction: rtl; text-align: right;" if is_arabic_ui else ""
    input_direction = "direction: rtl; text-align: right;" if is_arabic_ui else "direction: ltr; text-align: left;"
    st.html(f"""
        <style>
        .block-container {{ max-width: 1320px; padding-top: 2rem; padding-bottom: 3rem; }}
        h1, h2, h3 {{ letter-spacing: -0.02em; }}
        [data-testid="stSidebar"] {{ border-right: 1px solid #EADCE6; }}
        /* Home cards: every card in a row is as tall as the tallest, "Open" sits at the bottom */
        [data-testid="stHorizontalBlock"]:has([data-testid="stPageLink"]) > [data-testid="stColumn"] > [data-testid="stVerticalBlock"] > [data-testid="stLayoutWrapper"] {{ flex: 1 1 auto; }}
        [data-testid="stHorizontalBlock"]:has([data-testid="stPageLink"]) > [data-testid="stColumn"] > [data-testid="stVerticalBlock"] > [data-testid="stLayoutWrapper"] > [data-testid="stVerticalBlock"] {{ flex: 1 1 auto; height: 100%; }}
        [data-testid="stHorizontalBlock"]:has([data-testid="stPageLink"]) [data-testid="stElementContainer"]:has([data-testid="stPageLink"]) {{ margin-top: auto; }}

        /* Glossary terms in answers (glossary_markup.py): bold, dotted underline, meaning on hover or tap */
        .gl {{ position: relative; border-bottom: 1px dotted #8B4F7A; cursor: help; outline: none; }}
        .gl::after {{
            content: attr(data-tip); position: absolute; left: 50%; bottom: calc(100% + 8px); transform: translateX(-50%);
            width: max-content; max-width: min(320px, 80vw); padding: .55rem .7rem; border-radius: 10px;
            background: #3A2A36; color: #FFFFFF; font-size: .82rem; font-weight: 400; line-height: 1.45;
            white-space: normal; text-align: start; box-shadow: 0 6px 18px rgba(58, 42, 54, .25);
            opacity: 0; visibility: hidden; transition: opacity .12s; z-index: 1000; pointer-events: none;
        }}
        .gl:hover::after, .gl:focus::after {{ opacity: 1; visibility: visible; }}

        /* The + menu: wide enough for the file list and the document-type choices */
        [data-testid="stPopoverBody"]:has([data-testid="stFileUploader"]) {{ width: min(460px, 92vw); max-width: 92vw; }}

        /* Composer: the + button and the chat bar share one height, radius and colour, on one row */
        [data-testid="stChatInput"] {{ border-radius: 18px; min-height: 3.65rem; }}
        /* Files waiting to be sent: chips inside the chat bar, lined up with the text box (after the + button) */
        .st-key-composer-chips:has(.att-chips) {{
            flex-direction: row; flex-wrap: nowrap; align-items: center; gap: .3rem;
            padding-inline-start: 4.25rem; padding-bottom: .35rem;
        }}
        .st-key-composer-chips [data-testid="stElementContainer"] {{ width: auto !important; flex: 0 0 auto; }}
        .st-key-composer-chips [data-testid="stElementContainer"]:first-child {{ flex: 1 1 0; min-width: 0; }}
        .att-chips {{ display: flex; flex-wrap: wrap; gap: .4rem; }}
        .att-chip {{
            display: inline-flex; align-items: center; gap: .45rem; max-width: 220px; padding: .25rem .6rem .25rem .25rem;
            border: 1px solid #EADCE6; border-radius: 12px; background: #FFF7FB; font-size: .8rem; line-height: 1.2;
        }}
        .att-chip img, .att-doc {{
            width: 36px; height: 36px; flex: 0 0 36px; border-radius: 8px; object-fit: cover; background: #FBE6F1;
            display: inline-flex; align-items: center; justify-content: center; font-size: 1.1rem;
        }}
        .att-text {{ display: flex; flex-direction: column; min-width: 0; }}
        .att-name {{ overflow: hidden; text-overflow: ellipsis; white-space: nowrap; color: #3A2A36; direction: ltr; unicode-bidi: plaintext; text-align: start; }}
        .att-kind {{ color: #8B6A80; font-size: .72rem; }}

        .st-key-composer [data-testid="stHorizontalBlock"] {{ flex-wrap: nowrap; align-items: flex-end; gap: .6rem; }}
        .st-key-composer [data-testid="stColumn"]:first-child {{ flex: 0 0 3.65rem; width: 3.65rem; min-width: 3.65rem; }}
        .st-key-composer [data-testid="stColumn"]:last-child {{ flex: 1 1 0; width: auto; min-width: 0; }}
        .st-key-composer [data-testid="stPopoverButton"] {{
            width: 100%; height: 3.65rem; min-height: 3.65rem; padding: 0; justify-content: center;
            border-radius: 18px; background: #FFF2F8; border: 1px solid #EADCE6;
        }}
        .st-key-composer [data-testid="stPopoverButton"]:hover {{ border-color: #B37BA4; background: #FBE6F1; }}
        .st-key-composer [data-testid="stPopoverButton"] p {{ font-size: 1.6rem; line-height: 1; margin: 0; }}
        .st-key-composer [data-testid="stPopoverButton"] [aria-hidden="true"] {{ display: none; }}
        /* Pinned to the bottom of the screen while the chat scrolls (sticky keeps the main column's width). Streamlit
           wraps a keyed container in its own stLayoutWrapper, so the wrapper is what sticks. */
        [data-testid="stLayoutWrapper"]:has(> .st-key-composer) {{
            position: sticky; bottom: 0; z-index: 50;
            background: var(--st-background-color, #FFFCFE); padding: .6rem 0 .9rem;
            box-shadow: 0 -10px 14px -12px rgba(110, 60, 95, .25);
        }}
        /* A short chat (a new one) still has the bar at the bottom: the chat page fills the screen height and the
           bar takes the free space above it. Only on pages with the composer. */
        [data-testid="stMainBlockContainer"]:has(.st-key-composer) {{ display: flex; flex-direction: column; flex: 1 0 auto; }}
        [data-testid="stMainBlockContainer"]:has(.st-key-composer) > [data-testid="stVerticalBlock"] {{ flex: 1 0 auto; }}
        [data-testid="stLayoutWrapper"]:has(> .st-key-composer) {{ margin-top: auto; }}
        .st-key-welcome-banner {{
            border: 1px solid #EADCE6;
            border-left: 5px solid #B37BA4;
            border-radius: 18px;
            background: linear-gradient(115deg, rgba(255,159,211,.18), rgba(255,159,211,.035));
            padding: 1.3rem 1.5rem;
        }}
        .st-key-welcome-banner h2 {{ margin-top: .2rem; }}
        .stMarkdown, .stTextInput, .stTextArea {{ {direction} }}

        /* Each chat message follows its own detected language, not the UI language. */
        [class*="st-key-dir-rtl"] {{
            direction: rtl !important;
            text-align: right !important;
        }}
        [class*="st-key-dir-rtl"] [data-testid="stMarkdownContainer"],
        [class*="st-key-dir-rtl"] [data-testid="stMarkdownContainer"] p,
        [class*="st-key-dir-rtl"] [data-testid="stMarkdownContainer"] h1,
        [class*="st-key-dir-rtl"] [data-testid="stMarkdownContainer"] h2,
        [class*="st-key-dir-rtl"] [data-testid="stMarkdownContainer"] h3,
        [class*="st-key-dir-rtl"] [data-testid="stMarkdownContainer"] blockquote,
        [class*="st-key-dir-rtl"] .stCaption {{
            direction: rtl !important;
            text-align: right !important;
            unicode-bidi: plaintext;
        }}
        /* Keep list markers beside Arabic text rather than stranded on the opposite edge. */
        [class*="st-key-dir-rtl"] [data-testid="stMarkdownContainer"] ul,
        [class*="st-key-dir-rtl"] [data-testid="stMarkdownContainer"] ol {{
            direction: rtl !important;
            text-align: right !important;
            padding-right: 1.6rem !important;
            padding-left: 0 !important;
            margin-right: 0 !important;
            margin-left: 0 !important;
            list-style-position: outside;
        }}
        [class*="st-key-dir-rtl"] [data-testid="stMarkdownContainer"] li {{
            direction: rtl !important;
            text-align: right !important;
            padding-right: .15rem;
            padding-left: 0;
            margin-bottom: .35rem;
            unicode-bidi: plaintext;
        }}
        /* English messages remain LTR, including their lists and headings. */
        [class*="st-key-dir-ltr"] {{
            direction: ltr !important;
            text-align: left !important;
        }}
        [class*="st-key-dir-ltr"] [data-testid="stMarkdownContainer"],
        [class*="st-key-dir-ltr"] [data-testid="stMarkdownContainer"] p,
        [class*="st-key-dir-ltr"] [data-testid="stMarkdownContainer"] li,
        [class*="st-key-dir-ltr"] .stCaption {{
            direction: ltr !important;
            text-align: left !important;
        }}
        /* Code and preformatted snippets should not inherit Arabic direction. */
        [class*="st-key-dir-rtl"] code,
        [class*="st-key-dir-rtl"] pre,
        [class*="st-key-dir-rtl"] [data-testid="stCode"] {{
            direction: ltr !important;
            text-align: left !important;
            unicode-bidi: isolate;
        }}
        [data-testid="stChatInputTextArea"] {{
            {input_direction}
            unicode-bidi: plaintext;
        }}
        </style>
    """)

_ARABIC = re.compile(r"[؀-ۿݐ-ݿﭐ-﷿ﹰ-﻿]")
_LATIN = re.compile(r"[A-Za-z]")


def text_direction(text: str) -> str:
    """'rtl' when the text is mostly Arabic letters, otherwise 'ltr'."""
    arabic = len(_ARABIC.findall(text or ""))
    return "rtl" if arabic and arabic >= len(_LATIN.findall(text or "")) else "ltr"


def directed(text: str, key: str):
    """A container whose text runs in the direction of `text` (use as a context manager)."""
    digest = hashlib.sha1(f"{key}|{text}".encode("utf-8")).hexdigest()[:12]
    return st.container(key=f"dir-{text_direction(text)}-{digest}")


def render_text(text: str, key: str, glossary: bool = False, terms: list[dict] | None = None) -> None:
    """Markdown shown left-to-right for English and right-to-left for Arabic, whatever the interface language.
    glossary=True: medical terms in bold with their meaning on hover, in the language of the text; `terms` are the
    meanings the answer model added for this message (flags["terms"])."""
    with directed(text, key):
        if glossary:
            from medassist.glossary_markup import annotate

            st.markdown(annotate(text, "ar" if text_direction(text) == "rtl" else "en", terms),
                        unsafe_allow_html=True)
        else:
            st.markdown(text)


def reset_user_state() -> None:
    """Forget everything tied to the signed-in person (open conversations, selections, forms).

    Called on sign-in and sign-out so nothing from one account can leak into the next one in the same browser.
    Only the interface language is kept.
    """
    for key in list(st.session_state.keys()):
        if key != "ui_lang":
            del st.session_state[key]


def current_user() -> CurrentUser | None:
    return st.session_state.get("user")


def require_role(lang: str, *roles: Role) -> CurrentUser:
    user = current_user()
    if user is None:
        st.info(t("please_login", lang))
        st.stop()
    if roles and user.role not in roles:
        st.error(t("not_authorized", lang))
        st.stop()
    return user


def render_document_data(data: dict | None, lang: str = "en") -> None:
    """What was found in a document: lab values, radiology findings, notes, then technical details."""
    if not data:
        return
    ra_use = data.get("ra_use")
    if ra_use == "image_not_read":
        st.info(t("doc_scan_note", lang))
        if data.get("dicom"):
            d = data["dicom"]
            st.caption(" · ".join(x for x in (d.get("modality"), d.get("body_part"), d.get("study_date")) if x))
    elif ra_use == "not_used":
        st.caption(t("doc_not_used", lang) + (f" ({data['description']})" if data.get("description") else ""))
    elif ra_use == "no_text":
        st.caption(t("doc_no_text", lang))
    if data.get("labs"):
        _lab_table(data["labs"], lang)
    rad = data.get("radiology") or {}
    if rad:
        summary = rad.get("summary_en") if lang == "en" else rad.get("summary_ar")
        if summary:
            render_text(summary, f"rad-{id(data)}")
        if rad.get("findings"):
            st.caption(t("doc_findings", lang))
            st.markdown("\n".join(
                f"- **{f['finding'].replace('_', ' ')}** ({t('finding_' + f['status'], lang)})"
                + (f": {f['location']}" if f.get("location") else "") for f in rad["findings"]))
    if data.get("error"):
        st.error(data["error"])
    rest = {k: v for k, v in data.items()
            if k not in ("labs", "radiology", "error", "ra_use", "detected", "description", "dicom",
                         "labs_confirmed")}
    if rest:  # callers render this inside an expander, and Streamlit forbids nested expanders
        st.caption("Processing details")
        st.json(rest, expanded=False)


def _lab_table(rows: list[dict], lang: str) -> None:
    from medassist.labs import label

    st.dataframe([{
        t("col_test", lang): label(r.get("test_code"), r.get("test_name", ""), lang),
        t("col_value", lang): r.get("value_text", ""),
        t("col_unit", lang): r.get("unit", ""),
        t("col_range", lang): r.get("reference_range", ""),
        t("col_flag", lang): t(f"flag_{r.get('flag', 'unknown')}", lang),
        t("col_date", lang): str(r.get("taken_on") or ""),
    } for r in rows], width="stretch", hide_index=True)


UPLOAD_KINDS = ("auto", "lab_report", "radiology_report", "scan_image", "medical_document")
_EXTRA_IMAGE_SUFFIXES = {"webp", "bmp", "tif", "tiff", "gif"}  # not read by the records pipeline: saved as a JPEG copy


def _tx(key: str, lang: str, en: str, ar: str | None = None) -> str:
    """UI text from i18n when the key exists there, otherwise the inline English / Arabic fallback."""
    text = t(key, lang)
    if text != key:
        return text
    return ar if (ar and lang.startswith("ar")) else en


def _kind_label(kind: str, lang: str) -> str:
    return t("upload_auto" if kind == "auto" else f"kind_{kind}", lang)


def _save_patient_document(patient_id: int, filename: str, data: bytes, content_type: str, kind: str, lang: str) -> bool:
    """Store one file in the patient's records under its document type and run the processing pipeline on it.

    Used by the chat composer's + menu. Shows its own error message and returns False when nothing was saved.
    """
    from medassist.db import repository as repo
    from medassist.db.models import Document, DocumentKind
    from medassist.db.session import session_scope
    from medassist.documents import processing, storage

    max_mb = 25
    if len(data) > max_mb * 1024 * 1024:
        st.error(f"{filename}: " + t("upload_too_large", lang).format(max_mb=max_mb))
        return False
    with session_scope() as db:
        patient = repo.get_patient(db, patient_id)
        if patient is None:
            st.error(t("upload_patient_missing", lang))
            return False
        try:
            data, dicom_info = processing.prepare_upload(data, filename, content_type)
        except Exception as exc:  # e.g. not a readable DICOM file: store nothing
            st.error(f"{filename}: {exc}")
            return False
        try:
            uri = storage.save(patient.patient_code, filename, data, content_type)
        except Exception:  # e.g. a wrong storage setting: tell the patient, keep the details in the log
            logging.getLogger(__name__).exception("Saving an upload failed")
            st.error(t("upload_storage_failed", lang))
            return False
        doc = Document(
            patient_id=patient_id,
            kind=DocumentKind.medical_document if kind == "auto" else DocumentKind(kind),
            filename=filename,
            content_type=content_type,
            storage_uri=uri,
        )
        processing.process(doc, data, auto_detect=kind == "auto", dicom_info=dicom_info)
        db.add(doc)
    return True


def _render_patient_upload(patient_id: int, lang: str, mode: str, allow_upload: bool = True) -> None:
    """List the signed-in patient's saved documents (and let them confirm lab values) on a chat page.

    With allow_upload=True an upload form is shown as well. The RA chat passes False: files are added from the
    composer's + menu, saved with the document type chosen there.
    """
    from medassist.db import repository as repo
    from medassist.db.session import session_scope
    from medassist.documents import storage

    if allow_upload:
        allowed = ["pdf", "png", "jpg", "jpeg", "txt", "dcm"]
        with st.expander("Manage saved patient records", expanded=False):
            with st.form(f"chat_upload_{mode}", clear_on_submit=True):
                kind = st.selectbox(t("upload_type", lang), UPLOAD_KINDS, key=f"chat_upload_kind_{mode}",
                                    format_func=lambda k: _kind_label(k, lang))
                uploaded = st.file_uploader(
                    t("upload_file", lang), type=allowed, key=f"chat_upload_file_{mode}"
                )
                submitted = st.form_submit_button(t("upload_submit", lang))

            if submitted and uploaded is not None:
                with st.spinner(t("upload_processing", lang)):
                    saved = _save_patient_document(
                        patient_id, uploaded.name, uploaded.getvalue(),
                        uploaded.type or "application/octet-stream", kind, lang,
                    )
                if saved:
                    st.success(t("upload_success", lang).format(filename=uploaded.name))

    with session_scope() as db:
        documents = repo.list_documents(db, patient_id)
    for document in documents:
        data = document.extracted_data or {}
        if data.get("labs") and not data.get("labs_confirmed"):
            _confirm_labs(document, lang, mode)
    if documents:
        with st.expander(t("uploaded_documents", lang), expanded=False):
            for document in documents:
                with st.container(border=True):
                    st.markdown(
                        f"**{document.uploaded_at:%Y-%m-%d} · {t('kind_' + document.kind.value, lang)} · "
                        f"{document.filename}**"
                    )
                    if document.kind.value in ("scan_image", "xray", "mri", "ultrasound") \
                            and document.content_type.startswith("image/"):
                        try:
                            st.image(storage.load(document.storage_uri), width=320)
                        except Exception:  # the stored file may be gone (local dev); the record still shows
                            pass
                    render_document_data(document.extracted_data, lang)
                    if document.extracted_text:
                        st.text_area(
                            "Extracted text", document.extracted_text[:5000], height=200,
                            disabled=True, key=f"chat_document_text_{mode}_{document.id}",
                        )


def _confirm_labs(document, lang: str, mode: str) -> None:
    """The patient checks and corrects values read from a lab report before they count anywhere."""
    rows = document.extracted_data["labs"]
    columns = {"test_name": t("col_test", lang), "value_text": t("col_value", lang), "unit": t("col_unit", lang),
               "reference_range": t("col_range", lang), "taken_on": t("col_date", lang)}
    with st.container(border=True):
        st.markdown(f"**{t('labs_confirm_title', lang).format(filename=document.filename)}**")
        st.caption(t("labs_confirm_help", lang))
        edited = st.data_editor(
            [{k: str(r.get(k) or "") for k in columns} for r in rows],
            column_config={k: st.column_config.TextColumn(v) for k, v in columns.items()},
            num_rows="dynamic", hide_index=True, width="stretch", key=f"labs_edit_{mode}_{document.id}",
        )
        from medassist import labs

        if labs.consistency_notes(list(edited)):
            st.warning(t("labs_check_values", lang))
        if st.button(t("labs_confirm", lang), type="primary", key=f"labs_confirm_{mode}_{document.id}"):
            n = confirm_lab_document(document.id, document.patient_id, list(edited))
            st.toast(t("labs_confirmed", lang).format(n=n))
            st.rerun()


def confirm_lab_document(document_id: int, patient_id: int, rows: list[dict]) -> int:
    """Save the patient's checked values as the time series and mark the document confirmed. Returns the count."""
    from medassist import labs
    from medassist.db.models import Document
    from medassist.db.session import session_scope

    with session_scope() as db:
        doc = db.get(Document, document_id)
        if doc is None or doc.patient_id != patient_id:  # only ever the signed-in patient's own document
            raise PermissionError("This document does not belong to the signed-in patient.")
        fallback = doc.uploaded_at.date()
        saved = labs.save_confirmed(db, patient_id, doc.id, rows, fallback_date=fallback)
        doc.extracted_data = {**doc.extracted_data, "labs_confirmed": True, "labs": [
            {**{k: getattr(r, k) for k in ("test_code", "test_name", "value_text", "value_num", "unit",
                                           "reference_range", "flag")},
             "taken_on": str(r.taken_on or "")} for r in saved]}
        return len(saved)


def render_evidence(patient_id: int, lang: str) -> None:
    """Toward / against / missing lists for RA. Never a verdict."""
    from medassist import evidence
    from medassist.db.session import session_scope

    with session_scope() as db:
        facts = evidence.gather(db, patient_id)
    lists = evidence.summary(facts, lang)
    with st.expander(t("evidence_title", lang), icon=":material/checklist:"):
        cols = st.columns(3)
        for col, key in zip(cols, ("toward", "against", "missing")):
            with col:
                st.markdown(f"**{t('evidence_' + key, lang)}**")
                st.markdown("\n".join(f"- {x}" for x in lists[key]) or t("evidence_none", lang))
        st.caption(t("evidence_note", lang))


# Specialist chat → (page, handoff card text, button text); English and Arabic.
SPECIALIST_PAGES = {
    "ra": ("pages/2_RA_Specialist.py",
           ("You can continue with the RA Specialist chat. Your summary will be carried over.",
            "يمكنك استكمال المحادثة مع أخصائي الروماتيزم، وسيتم نقل ملخص الأعراض والإجابات السابقة."),
           ("Continue in the RA Specialist chat", "متابعة في محادثة أخصائي الروماتيزم")),
    "lung": ("pages/6_Lung_Cancer.py",
             ("You can continue with the Lung Cancer Specialist chat. Your summary will be carried over.",
              "يمكنك استكمال المحادثة مع أخصائي أورام الرئة، وسيتم نقل ملخص الأعراض والإجابات السابقة."),
             ("Continue in the Lung Cancer Specialist chat", "متابعة في محادثة أخصائي أورام الرئة")),
}


def _continue_in_specialist_chat(specialty: str, patient_id: int, flags: dict, lang: str, key: str) -> None:
    """Button that opens a new specialist conversation carrying the summary of what was said in the General chat."""
    from medassist.graphs.chat import open_specialist_conversation

    page, _hint, (label_en, label_ar) = SPECIALIST_PAGES[specialty]
    button_label = (_tx("handoff_continue", lang, label_en, label_ar) if specialty == "ra"
                    else (label_ar if lang.startswith("ar") else label_en))
    if st.button(button_label, key=f"handoff-{key}", type="primary", icon=":material/arrow_forward:"):
        opened = st.session_state.setdefault(f"{specialty}_handoffs", {})  # one conversation per handoff answer
        if key not in opened:
            opened[key] = open_specialist_conversation(specialty, patient_id, flags.get("handoff_summary", ""), lang,
                                                       language=flags.get("language"))
        st.session_state[f"conversation_id_{specialty}"] = opened[key]
        st.switch_page(page)


def render_claim_check(check: dict | None, lang: str) -> None:
    """Under an answer: whether each cited statement was found in its source, and which ones were not."""
    if not check or not check.get("total"):
        return
    total, supported = check["total"], check.get("supported", 0)
    if supported == total:
        st.caption(":material/verified: " + t("claims_all_supported", lang).format(n=total))
        return
    doubtful = [c for c in check.get("claims", []) if c.get("verdict") != "supported"]
    with st.expander(":material/info: " + t("claims_some_unsupported", lang).format(n=len(doubtful), total=total)):
        st.caption(t("claims_unsupported_help", lang))
        for c in doubtful:
            cites = ", ".join(f"[{n}]" for n in c.get("cites", []))
            st.markdown(f"- {c['text']} {cites} — *{t('claim_' + c['verdict'], lang)}*")


def render_flags(flags: dict | None, lang: str, key: str = "", patient_id: int | None = None,
                 conversation_id: int | None = None, show_specialist: bool = True) -> None:
    """Render answer extras; show the specialist handoff only on its latest occurrence."""
    flags = flags or {}
    if flags.get("cached"):
        st.caption(":material/history: " + _tx(
            "answer_cached", lang, "Same answer as when you asked this before (your details have not changed since).",
            "نفس الإجابة اللي اتقالت لما سألت السؤال ده قبل كده (بياناتك ما اتغيرتش من وقتها)."))
    render_claim_check(flags.get("claim_check"), lang)
    if flags.get("emergency"):
        with st.container(border=True):
            st.markdown(f"**:material/local_hospital: {t('emergency_find_hospital_hint', lang)}**")
            try:
                st.page_link("pages/7_Hospitals.py", label=t("emergency_find_hospital", lang),
                             icon=":material/near_me:")
            except Exception:
                pass
            if flags.get("emergency_status") == "resolved":
                st.caption(_tx("emergency_already_assessed", lang, "Patient marked this alert as medically assessed.",
                               "تم تسجيل أن هذا التنبيه خضع للتقييم الطبي."))
            elif patient_id and conversation_id and key:
                if st.button(
                    _tx("emergency_assessed", lang, "I have contacted emergency services / been medically assessed",
                        "تواصلت مع الإسعاف / تم تقييمي طبياً"),
                    key=f"emergency-assessed-{key}",
                ):
                    from medassist.graphs.chat import update_emergency_status
                    update_emergency_status(patient_id, conversation_id)
                    st.success(_tx("emergency_status_saved", lang, "Thank you. The earlier alert is marked as assessed.",
                                   "شكراً، تم تسجيل أن التنبيه السابق خضع للتقييم الطبي."))
                    st.rerun()
    elif flags.get("emergency_context"):
        st.info(_tx(
            "emergency_unresolved_reminder", lang,
            "Earlier you reported symptoms that may need urgent assessment. If they are still happening or have not been medically assessed, contact emergency services (Egypt: 123) now. If they have been assessed, mark the earlier alert as assessed in that message.",
            "ذكرت سابقاً أعراضاً قد تحتاج إلى تقييم عاجل. إذا كانت ما زالت موجودة أو لم يتم تقييمك طبياً، اتصل بالإسعاف (في مصر: 123) الآن. إذا تم تقييمك، حدّث حالة التنبيه من الرسالة السابقة."
        ))
    if flags.get("further_reading"):
        with st.expander("🔗 " + ("قراءات إضافية" if lang.startswith("ar") else "Further reading")):
            for r in flags["further_reading"]:
                st.markdown(f"- [{r['title']}]({r['url']}) — {r['publisher']}")
    specialty = flags.get("suggest_specialist")
    if specialty in SPECIALIST_PAGES and show_specialist:
        page, (hint_en, hint_ar), _button = SPECIALIST_PAGES[specialty]
        with st.container(border=True):
            hint = (_tx("handoff_hint", lang, hint_en, hint_ar) if specialty == "ra"
                    else (hint_ar if lang.startswith("ar") else hint_en))
            st.markdown(f"**:material/medical_information: {hint}**")
            try:
                if patient_id and key:
                    _continue_in_specialist_chat(specialty, patient_id, flags, lang, key)
                else:
                    st.page_link(page, label=t(f"{specialty}_chat", lang))
            except Exception:  # page registry unavailable (e.g. page rendered on its own); the hint above still shows
                pass


def cited_sources(sources: list[dict], answer: str | None) -> list[tuple[int, dict]]:
    """(number, source) for the sources the answer cites, keeping their numbers so "[3]" in the text still matches
    "[3]" in the list. Sources that were searched but not cited (a greeting, an answer from memory) are left out.
    answer=None lists them all."""
    numbered = list(enumerate(sources or [], 1))
    if answer is None:
        return numbered
    from medassist.verify import cited_numbers

    used = cited_numbers(answer)
    return [(i, s) for i, s in numbered if i in used]


def render_sources(sources: list[dict], lang: str, answer: str | None = None) -> None:
    shown = cited_sources(sources, answer)
    if not shown:
        return
    with st.expander(f"📚 {t('sources', lang)} ({len(shown)})"):
        for i, s in shown:
            label = s.get("title") or s.get("url") or "Source"
            meta = " · ".join(x for x in [s.get("publisher"), str(s.get("year") or ""), s.get("origin")] if x)
            line = f"**[{i}]** [{label}]({s['url']})" if s.get("url") else f"**[{i}]** {label}"
            st.markdown(f"{line}  \n<small>{meta}</small>", unsafe_allow_html=True)
            also = s.get("also_cited") or []
            if also:
                links = ", ".join(
                    f"[{c.get('publisher') or c.get('title') or 'source'}]({c['url']})" if c.get("url")
                    else (c.get("publisher") or c.get("title") or "source") for c in also)
                st.markdown(f"<small>↳ {t('also_stated_by', lang)}: {links}</small>", unsafe_allow_html=True)


def _thumbnail(data: bytes, size: int = 520) -> bytes:
    """A small JPEG of a sent picture, kept in the session so the chat can show it again."""
    from io import BytesIO

    from PIL import Image

    try:
        with Image.open(BytesIO(data)) as image:
            image = image.convert("RGB")
            image.thumbnail((size, size))
            out = BytesIO()
            image.save(out, format="JPEG", quality=85)
            return out.getvalue()
    except Exception:
        return b""


_IMAGE_SUFFIXES = {"png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff", "gif"}


def _attachment_chips(attachments: list[dict], lang: str, show_kind: bool) -> str:
    """HTML chips for files waiting to be sent: a small preview for pictures, a page icon for documents."""
    import base64
    import html as html_mod

    chips = []
    for a in attachments:
        name = a["name"]
        suffix = name.lower().rsplit(".", 1)[-1] if "." in name else ""
        preview = '<span class="att-doc">📄</span>'
        if suffix in _IMAGE_SUFFIXES:
            thumb = _thumbnail(a["data"], 96)
            if thumb:
                preview = f'<img src="data:image/jpeg;base64,{base64.b64encode(thumb).decode()}" alt="">'
        kind = f'<span class="att-kind">{html_mod.escape(_kind_label(a["kind"], lang))}</span>' if show_kind else ""
        chips.append(f'<span class="att-chip" title="{html_mod.escape(name, quote=True)}">{preview}'
                     f'<span class="att-text"><span class="att-name">{html_mod.escape(name)}</span>{kind}</span></span>')
    return '<div class="att-chips">' + "".join(chips) + "</div>"


def _render_sent_attachments(flags: dict, images: dict[str, bytes], lang: str) -> None:
    """Under a patient's message: the pictures (while this session has them) and a chip for every other attachment."""
    for item in flags.get("attachments") or []:
        name = item.get("name", "")
        if item.get("image") and images.get(name):
            st.image(images[name], caption=name, width=260)
        else:
            st.caption(":material/attach_file: " + name.replace("_", "\\_"))
        if item.get("saved_kind"):
            st.caption(":material/save: " + _tx(
                "attach_saved", lang, "Saved to your records: {filename} ({kind})",
                "تم الحفظ في سجلّك: {filename} ({kind})").format(filename=name, kind=_kind_label(item["saved_kind"], lang)))
    if flags.get("joint_map"):
        st.caption(t("joint_map_attached", lang))


def _joint_marks(conversation_id: int) -> dict[str, list[str]]:
    """Joint findings marked so far in this conversation, read without drawing the map."""
    state = st.session_state.get(f"ra_joint_map_{conversation_id}") or {}
    marks = {site: [k for k in kinds if k in JOINT_FINDINGS] for site, kinds in (state.get("marks") or {}).items()}
    return {site: kinds for site, kinds in marks.items() if kinds}


JOINT_FINDINGS = ("swollen", "tender")


def _render_joint_map(conversation_id: int, lang: str, open_key: str | None = None) -> dict[str, list[str]]:
    """Render the RA-only clickable symptom map and return selected joint findings.

    The caller decides when the map is shown (once per conversation, then only on request); `open_key` is the
    session flag that the Done button clears.
    """
    from streamlit_image_coordinates import streamlit_image_coordinates

    from medassist.joint_map import body_map, foot_map, hand_map, joint_label, map_labels

    state_key = f"ra_joint_map_{conversation_id}"
    state = st.session_state.setdefault(state_key, {"marks": {}, "clicks": {}})
    marks: dict[str, list[str]] = state.setdefault("marks", {})
    clicks: dict[str, float] = state.setdefault("clicks", {})
    for site in list(marks):  # drop anything other than the two findings (an older bug could save "None")
        marks[site] = sorted(k for k in marks[site] if k in JOINT_FINDINGS)
        if not marks[site]:
            marks.pop(site)

    with st.container(border=True):
        head, done = st.columns([5, 1], vertical_alignment="center")
        head.markdown(f"**:material/accessibility_new: {t('joint_map', lang)}**")
        if open_key and done.button(_tx("joint_map_done", lang, "Done", "تم"), type="primary", width="stretch",
                                    key=f"ra_joint_map_done_{conversation_id}"):
            st.session_state[open_key] = False  # marks stay and are sent with the next message
            st.rerun()
        st.caption(t("joint_map_help", lang))
        mode_key = f"ra_joint_map_mode_{conversation_id}"

        def _keep_a_mode() -> None:  # clicking the chosen option again would leave none chosen; keep the last one
            last_key = mode_key + "_last"
            if st.session_state.get(mode_key) is None:
                st.session_state[mode_key] = st.session_state.get(last_key, "tender")
            st.session_state[last_key] = st.session_state[mode_key]

        mark_as = st.segmented_control(
            t("joint_map_mark_as", lang), ["tender", "swollen", "both"],
            format_func=lambda value: _tx(f"joint_{value}", lang, "Both", "الاثنين معًا"),
            key=mode_key, default="tender", width="stretch", on_change=_keep_a_mode,
        ) or "tender"
        cols = st.columns([1, 1.45, 1.45])
        for column, region, renderer in (
            (cols[0], "body", body_map),
            (cols[1], "hands", hand_map),
            (cols[2], "feet", foot_map),
        ):
            with column:
                image, locations = renderer(marks, lang)
                left, right, under = map_labels(region, lang)
                # dir="ltr" keeps "your right" over the left of the picture in Arabic too, where the picture is.
                st.html('<div dir="ltr" style="display:flex;justify-content:space-between;'
                        f'font-size:.8rem;color:#32455B;margin-bottom:-.6rem"><span>{left}</span><span>{right}</span></div>')
                value = streamlit_image_coordinates(
                    image,
                    # "stretch" fits the picture to its column; "content" kept the full size and cut it off in
                    # narrow windows. Clicks are scaled by the size shown (below), so they still hit the right joint.
                    width="stretch",
                    key=f"ra_joint_map_v2_{conversation_id}_{region}",
                    cursor="pointer",
                )
                if under:
                    st.caption(under)
                if value and (value.get("unix_time") is not None or value.get("timestamp") is not None):
                    timestamp = value.get("unix_time", value.get("timestamp"))
                    if timestamp != clicks.get(region):
                        x, y = float(value.get("x", -1)), float(value.get("y", -1))
                        rendered_width = float(value.get("width") or image.width)
                        rendered_height = float(value.get("height") or image.height)
                        x /= rendered_width
                        y /= rendered_height
                        nearest, distance = min(
                            ((site, ((x - px / image.width) ** 2 + (y - py / image.height) ** 2) ** 0.5)
                             for site, (px, py) in locations.items()),
                            key=lambda item: item[1],
                        )
                        clicks[region] = timestamp
                        if distance <= 0.055:
                            selected = set(marks.get(nearest, []))
                            if mark_as == "both":  # mark both findings, or clear the joint if it already has both
                                selected = set() if selected == set(JOINT_FINDINGS) else set(JOINT_FINDINGS)
                            elif mark_as in selected:
                                selected.remove(mark_as)
                            else:
                                selected.add(mark_as)
                            if selected:
                                marks[nearest] = sorted(selected)
                            else:
                                marks.pop(nearest, None)
                            state["marks"], state["clicks"] = marks, clicks
                            st.session_state[state_key] = state
                            st.rerun()

        st.caption(t("joint_map_legend", lang))
        if marks:
            lines = [
                f"- {joint_label(site, lang)}: " + ", ".join(t(f"joint_{kind}", lang) for kind in kinds)
                for site, kinds in sorted(marks.items())
            ]
            st.markdown("\n".join(lines))
            if st.button(t("joint_map_clear", lang), key=f"ra_joint_map_clear_{conversation_id}"):
                state["marks"] = {}
                st.session_state[state_key] = state
                st.rerun()
        else:
            st.caption(t("joint_map_empty", lang))
        st.info(t("joint_map_notice", lang))
    return {site: list(kinds) for site, kinds in marks.items()}


def render_chat(mode: str, lang: str) -> None:
    """Chat UI shared by the General, RA and lung cancer pages."""
    from medassist.db import repository as repo
    from medassist.db.session import session_scope
    from medassist.graphs.chat import run_chat

    user = require_role(lang, Role.patient)
    chat_type = ChatType(mode)
    state_key = f"conversation_id_{mode}"

    with session_scope() as db:
        patient = repo.get_patient(db, user.patient_id)
        patient_code = patient.patient_code
        rows = repo.list_conversations(db, user.patient_id, chat_type)  # newest first
        # The number makes every label unique: the browser sends the history list's choice back as its label, and two
        # chats with the same label (same minute, same title) would both be read as the first of them.
        convs = [(c.id, f"#{len(rows) - i} · {c.created_at:%Y-%m-%d %H:%M} · {c.title}") for i, c in enumerate(rows)]
    own_ids = [c[0] for c in convs]
    if st.session_state.get(state_key) not in own_ids:  # only ever open this patient's own conversations
        st.session_state.pop(state_key, None)

    if state_key not in st.session_state and convs:
        # First visit after signing in: start fresh. The newest chat is reused while it is still empty, so visits
        # without a question do not leave a trail of blank chats; older chats stay in the history list.
        with session_scope() as db:
            if not repo.recent_messages(db, convs[0][0], 1):
                st.session_state[state_key] = convs[0][0]

    with st.sidebar:
        if st.button(t("new_chat", lang), icon=":material/add_comment:", type="primary", width="stretch") or state_key not in st.session_state:
            with session_scope() as db:
                st.session_state[state_key] = repo.create_conversation(db, user.patient_id, chat_type).id
            st.rerun()
        if convs:
            ids = [c[0] for c in convs]
            current = st.session_state.get(state_key, ids[0])
            current = current if current in ids else ids[0]
            # A chat's title, and so its label, changes after its first question, so the browser could send back an
            # old label that matches no chat; Streamlit then falls back to the first chat in the list, which moved
            # patients out of the chat they were in. So the list is a new widget whenever any label changes (no old
            # label can come back), it starts on the open chat, and only a pick by the patient opens another chat.
            labels_tag = zlib.crc32(repr(convs).encode("utf-8"))
            history_key = f"chat_history_choice_{mode}_{labels_tag}_{current}"

            def _open_picked() -> None:  # runs before the rerun, so the open chat follows the patient's choice
                st.session_state[state_key] = st.session_state[history_key]

            st.selectbox(t("chat_history", lang), ids, index=ids.index(current), format_func=dict(convs).get,
                         key=history_key, on_change=_open_picked)

    conversation_id = st.session_state[state_key]
    st.caption(t("disclaimer", lang))
    if mode in ("ra", "lung"):  # saved records are listed here; new files are added from the composer's + menu
        _render_patient_upload(user.patient_id, lang, mode, allow_upload=False)
    if mode == "ra":
        render_evidence(user.patient_id, lang)

    with session_scope() as db:
        messages = repo.recent_messages(db, conversation_id, 200)
        history = [(m.id, m.role, m.content, m.citations or [], m.flags or {}) for m in messages]

    # Historical handoff messages remain in the transcript, but only the newest one
    # gets an actionable card. This avoids repeating the same specialist button.
    handoff_ids = [mid for mid, role, _content, _cites, flags in history
                   if role == "assistant" and flags.get("suggest_specialist")]
    latest_handoff_id = max(handoff_ids) if handoff_ids else None
    sent_images = st.session_state.get(f"chat_sent_images_{conversation_id}", {})
    for message_id, role, content, cites, flags in history:
        with st.chat_message(role):
            if role == "user":
                render_text(flags.get("display_text") or content, f"msg-{message_id}")
                _render_sent_attachments(flags, sent_images.get(message_id, {}), lang)
                continue
            render_text(content, f"msg-{message_id}", glossary=role == "assistant", terms=flags.get("terms"))
            if role == "assistant":
                render_sources(cites, lang, answer=content)
                render_flags(flags, lang, key=f"msg-{message_id}", patient_id=user.patient_id,
                             show_specialist=(message_id == latest_handoff_id))
    # The composer sits in a row with the + menu, so Streamlit draws it in place instead of pinning it to the bottom.
    # A new question and its answer are drawn into this slot, right after the history and above the composer.
    new_turn = st.container()

    # The joint map opens by itself once, when an RA conversation starts, and again only when the patient asks for it.
    map_open_key = f"ra_joint_map_open_{conversation_id}"
    map_was_open = False
    joint_marks: dict[str, list[str]] = {}
    if mode == "ra":
        st.session_state.setdefault(map_open_key, not history)
        map_was_open = bool(st.session_state[map_open_key])
        joint_marks = (_render_joint_map(conversation_id, lang, map_open_key) if map_was_open
                       else _joint_marks(conversation_id))

    # A compact + menu keeps attachments inside the composer instead of a separate upload panel.
    pending_key = f"chat_pending_attachments_{mode}_{conversation_id}"
    upload_counter_key = f"chat_attachment_counter_{mode}_{conversation_id}"
    st.session_state.setdefault(pending_key, [])
    chat_key = f"chat_input_{mode}_{conversation_id}"
    sending = bool(st.session_state.get(chat_key))  # the chat bar's value is known before it is drawn
    if sending:  # the files go with this message: the + menu starts empty now, not one click later
        st.session_state[upload_counter_key] = st.session_state.get(upload_counter_key, 0) + 1
    upload_counter = st.session_state.setdefault(upload_counter_key, 0)
    # The specialist chats keep attachments in the patient's records; General only reads them once.
    saves_files = mode in ("ra", "lung")

    tools_slot = st.container(key="chat-tools")  # joint-map button; filled in after the + menu ran

    with st.container(key="composer"):
        chips_slot = st.container(key="composer-chips")  # files waiting to be sent, right above the chat bar
        left, right = st.columns([1, 14], vertical_alignment="bottom")
        with left:
            with st.popover("＋", help=_tx("attach_help", lang, "Attach images or documents", "إرفاق صور أو مستندات"),
                            use_container_width=True):
                if saves_files:
                    st.caption(_tx("attach_saves_note", lang,
                                   "Files are saved to your records under the document type you pick, and processed.",
                                   "تُحفظ الملفات في سجلّك بنوع المستند الذي تختاره وتتم معالجتها."))
                    file_types = ["pdf", "png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff", "gif", "txt", "dcm"]
                    uploader_help = _tx("attach_types_help", lang,
                                        "Images are also sent to the vision model; PDF and TXT text is added to your question.",
                                        "تُرسل الصور أيضًا إلى نموذج الرؤية، ويُضاف نص ملفات PDF وTXT إلى سؤالك.")
                else:
                    file_types = ["png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff", "gif", "pdf", "txt"]
                    uploader_help = ("Images are sent to the vision model. PDF and TXT text is extracted and added to your "
                                     "prompt. DICOM files should be uploaded through Patient Documents.")
                selected_files = st.file_uploader(
                    _tx("attach_label", lang, "Add images or documents", "أضف صورًا أو مستندات"),
                    type=file_types,
                    accept_multiple_files=True,
                    key=f"chat_attachments_{mode}_{conversation_id}_{upload_counter}",
                    help=uploader_help,
                )
                if selected_files and len(selected_files) > 10:
                    st.error(_tx("attach_too_many", lang, "Please attach no more than 10 files per message.",
                                 "يرجى إرفاق 10 ملفات كحد أقصى لكل رسالة."))
                elif selected_files:
                    items = []
                    for i, f in enumerate(selected_files):
                        kind = "auto"
                        if saves_files:  # every file gets its own document type
                            kind = st.selectbox(
                                f.name.replace("_", "\\_"), UPLOAD_KINDS, format_func=lambda k: _kind_label(k, lang),
                                key=f"chat_attach_kind_{mode}_{conversation_id}_{upload_counter}_{getattr(f, 'file_id', i)}",
                            )
                        items.append({"name": f.name, "data": f.getvalue(), "mime_type": f.type or "", "kind": kind})
                    st.session_state[pending_key] = items
                elif not sending:  # while sending, the fresh uploader is empty but the files are still on their way
                    st.session_state[pending_key] = []
        with right:
            prompt = st.chat_input(t("ask", lang), key=chat_key)

    attachments = st.session_state.get(pending_key, [])
    with chips_slot:
        if attachments and not prompt:  # once sent, the files belong to the message, not the chat bar
            st.markdown(_attachment_chips(attachments, lang, saves_files), unsafe_allow_html=True)
            if st.button(":material/close:", key=f"chat_attach_clear_{mode}_{conversation_id}", type="tertiary",
                         help=_tx("attach_remove", lang, "Remove attachments", "إزالة المرفقات")):
                st.session_state[pending_key] = []
                st.session_state[upload_counter_key] = upload_counter + 1  # a fresh uploader, so the files do not come back
                st.rerun()
        elif attachments:  # just sent: blank the chips now, not only when the answer has finished
            st.empty()
            st.empty()
    with tools_slot:
        if mode == "ra" and not map_was_open:
            map_button, map_note = st.columns([1, 3], vertical_alignment="center")
            if map_button.button(t("joint_map", lang), icon=":material/accessibility_new:", width="stretch",
                                 key=f"ra_joint_map_show_{conversation_id}"):
                st.session_state[map_open_key] = True
                st.rerun()
            if joint_marks:
                map_note.caption(_tx("joint_map_pending", lang,
                                     "{n} joint(s) marked. They are sent with your next message.",
                                     "تم تحديد {n} مفصل. ستُرسل مع رسالتك التالية.").format(n=len(joint_marks)))

    if prompt:
        image_payloads = []
        extracted_documents = []
        to_save: list[dict] = []  # files to store in the patient's records (RA chat)
        total_bytes = sum(len(item["data"]) for item in attachments)
        if total_bytes > 25 * 1024 * 1024:
            st.error("Please keep the total attachment size below 25 MB.")
            st.stop()
        for item in attachments:
            name, raw, mime = item["name"], item["data"], item["mime_type"]
            kind = item.get("kind", "auto")
            suffix = name.lower().rsplit(".", 1)[-1] if "." in name else ""
            if suffix in {"png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff", "gif"}:
                from io import BytesIO
                from PIL import Image

                try:
                    with Image.open(BytesIO(raw)) as source:
                        source.seek(0)
                        source = source.convert("RGB")
                        source.thumbnail((2048, 2048))
                        output = BytesIO()
                        source.save(output, format="JPEG", quality=88, optimize=True)
                    image_payloads.append({"data": output.getvalue(), "mime_type": "image/jpeg", "filename": name})
                except Exception:
                    st.error(f"Could not read image: {name}")
                    st.stop()
                if suffix in _EXTRA_IMAGE_SUFFIXES:
                    to_save.append({"name": name.rsplit(".", 1)[0] + ".jpg", "data": output.getvalue(),
                                    "content_type": "image/jpeg", "kind": kind})
                else:
                    to_save.append({"name": name, "data": raw, "content_type": mime or "application/octet-stream",
                                    "kind": kind})
            elif suffix == "pdf":
                from io import BytesIO
                from pypdf import PdfReader

                try:
                    reader = PdfReader(BytesIO(raw))
                    text = "\n".join(page.extract_text() or "" for page in reader.pages[:30])
                    extracted_documents.append(f"[Extracted text from {name}]\n{text[:20000]}")
                except Exception:
                    st.error(f"Could not read PDF: {name}")
                    st.stop()
                to_save.append({"name": name, "data": raw, "content_type": mime or "application/octet-stream",
                                "kind": kind})
            elif suffix == "txt":
                extracted_documents.append(f"[Text attachment: {name}]\n{raw.decode('utf-8', errors='replace')[:20000]}")
                to_save.append({"name": name, "data": raw, "content_type": mime or "application/octet-stream",
                                "kind": kind})
            elif suffix == "dcm":  # DICOM goes to the records pipeline only; there is nothing to read inline
                to_save.append({"name": name, "data": raw, "content_type": mime or "application/octet-stream",
                                "kind": kind})

        saved_docs: list[tuple[str, str]] = []  # (file name, chosen document type) for what reached the records
        if saves_files and to_save:
            with st.spinner(t("upload_processing", lang)):
                for doc in to_save:
                    if _save_patient_document(user.patient_id, doc["name"], doc["data"], doc["content_type"],
                                              doc["kind"], lang):
                        saved_docs.append((doc["name"], doc["kind"]))

        joint_context = ""
        if joint_marks:
            from medassist.joint_map import joint_label

            tender = [joint_label(site, lang) for site, kinds in sorted(joint_marks.items()) if "tender" in kinds]
            swollen = [joint_label(site, lang) for site, kinds in sorted(joint_marks.items()) if "swollen" in kinds]
            tender_label = t("joint_tender", lang)
            swollen_label = t("joint_swollen", lang)
            observations = [
                f"{tender_label} ({len(tender)} marked sites): " + (", ".join(tender) or "none"),
                f"{swollen_label} ({len(swollen)} marked sites): " + (", ".join(swollen) or "none"),
            ]
            joint_context = (
                "\n\nPatient-reported joint map (self-reported symptoms, not clinician-confirmed examination findings; "
                "these counts are not an ACR/EULAR score):\n- " + "\n- ".join(observations)
            )
        attachment_context = "\n\n" + "\n\n".join(extracted_documents) if extracted_documents else ""
        if image_payloads:
            attachment_context += (
                f"\n\n[Patient attached {len(image_payloads)} image(s) for visual review: "
                + ", ".join(image["filename"] for image in image_payloads) + ".]"
            )
        chat_prompt = prompt + joint_context + attachment_context
        if joint_marks:  # keep the latest map so the evidence summary and doctor report can use it
            from medassist.db.models import JointMapEntry

            with session_scope() as db:
                db.add(JointMapEntry(patient_id=user.patient_id, marks=joint_marks))
        # Saved with the message so the chat shows what the patient typed and attached, not the text sent to the model.
        saved_kinds = dict(saved_docs)
        image_names = {image["filename"] for image in image_payloads}
        user_flags = {
            "display_text": prompt,
            "attachments": [{"name": item["name"], "image": item["name"] in image_names,
                             "saved_kind": saved_kinds.get(item["name"]) or saved_kinds.get(
                                 item["name"].rsplit(".", 1)[0] + ".jpg")} for item in attachments],
            "joint_map": bool(joint_marks),
        }
        thumbnails = {image["filename"]: _thumbnail(image["data"]) for image in image_payloads}
        with new_turn, st.chat_message("user"):
            render_text(prompt, "new-question")
            _render_sent_attachments(user_flags, thumbnails, lang)
        with new_turn, st.chat_message("assistant"):
            with st.spinner("…"):
                try:
                    result = run_chat(
                        mode, user.patient_id, patient_code, conversation_id, chat_prompt,
                        images=image_payloads, user_flags=user_flags,
                    )
                except Exception as exc:
                    st.error(f"Assistant unavailable: {exc}")
                    st.stop()
            if thumbnails and result.get("user_message_id"):
                # Pictures stay visible for this browser session only: the General chat does not store files.
                st.session_state.setdefault(f"chat_sent_images_{conversation_id}", {})[result["user_message_id"]] = thumbnails
            render_text(result["answer"], "new-answer", glossary=True,
                        terms=result.get("flags", {}).get("terms"))
            render_sources(result.get("sources", []), lang, answer=result["answer"])
            render_flags(result.get("flags", {}), lang, show_specialist=True)
        if not history:  # name the conversation after its first question
            with session_scope() as db:
                db.get(Conversation, conversation_id).title = prompt[:60]
        st.session_state[pending_key] = []  # the + menu was already emptied when the message was sent
        if joint_marks:
            st.session_state[f"ra_joint_map_{conversation_id}"] = {"marks": {}, "clicks": {}}
        if map_was_open:  # the map has done its job for this conversation; it comes back only when asked for
            st.session_state[map_open_key] = False
        if saved_docs:
            st.toast(_tx("attach_saved_toast", lang, "Saved {n} file(s) to your records.",
                         "تم حفظ {n} ملف في سجلّك.").format(n=len(saved_docs)), icon=":material/save:")
        lab_review_due = any(kind in ("auto", "lab_report") for _, kind in saved_docs)
        if result.get("flags", {}).get("suggest_specialist") or map_was_open or lab_review_due:
            st.rerun()  # redraw from saved history: stable handoff button key, map hidden, lab values ready to confirm