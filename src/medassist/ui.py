"""Shared Streamlit helpers: session, language/RTL, role guards, chat renderer."""
from __future__ import annotations

import hashlib
import re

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
    if "ui_language_choice" not in st.session_state:
        st.session_state["ui_language_choice"] = "English" if lang == "en" else "العربية"
    with st.sidebar:
        st.markdown("### :material/health_and_safety: MedAssist")
        choice = st.segmented_control(
            t("language", lang), ["English", "العربية"],
            key="ui_language_choice", label_visibility="collapsed",
            required=True,  # clicking the selected option again must not clear it
        )
        if choice in ("English", "العربية"):  # anything else (e.g. no selection) keeps the current language
            lang = "en" if choice == "English" else "ar"
        st.session_state["ui_lang"] = lang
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
        "profile": ":material/person:",
        "report": ":material/description:",
        "hospitals": ":material/local_hospital:",
        "doctor_portal": ":material/clinical_notes:",
        "knowledge_base": ":material/library_books:",
    }
    st.title(t(title_key, lang), icon=page_icons.get(title_key))
    return lang


def _apply_visual_style(lang: str) -> None:
    """Add small app-specific layout and brand accents on top of Streamlit's theme."""
    direction = "direction: rtl; text-align: right;" if is_rtl(lang) else ""
    st.html(f"""
        <style>
        .block-container {{ max-width: 1320px; padding-top: 2rem; padding-bottom: 3rem; }}
        h1, h2, h3 {{ letter-spacing: -0.02em; }}
        [data-testid="stSidebar"] {{ border-right: 1px solid #EADCE6; }}
        [data-testid="stChatInput"] {{ border-radius: 18px; }}
        .st-key-welcome-banner {{
            border: 1px solid #EADCE6;
            border-left: 5px solid #B37BA4;
            border-radius: 18px;
            background: linear-gradient(115deg, rgba(255,159,211,.18), rgba(255,159,211,.035));
            padding: 1.3rem 1.5rem;
        }}
        .st-key-welcome-banner h2 {{ margin-top: .2rem; }}
        .stMarkdown, .stTextInput, .stTextArea {{ {direction} }}
        /* Chat text and other user/model content follow their own language, not the interface language. */
        [class*="st-key-dir-rtl"], [class*="st-key-dir-rtl"] .stMarkdown,
        [class*="st-key-dir-rtl"] .stCaption {{ direction: rtl; text-align: right; }}
        [class*="st-key-dir-ltr"], [class*="st-key-dir-ltr"] .stMarkdown,
        [class*="st-key-dir-ltr"] .stCaption {{ direction: ltr; text-align: left; }}
        [data-testid="stChatInputTextArea"] {{ unicode-bidi: plaintext; text-align: start; }}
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


def render_text(text: str, key: str) -> None:
    """Markdown shown left-to-right for English and right-to-left for Arabic, whatever the interface language."""
    with directed(text, key):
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


def render_document_data(data: dict | None) -> None:
    """Extracted fields (Document Intelligence key-value pairs), lab table, then technical details."""
    if not data:
        return
    if data.get("fields"):
        st.caption("Fields found on the document")
        st.dataframe(data["fields"], width="stretch", hide_index=True)
    if data.get("labs"):
        st.caption("Lab results")
        st.dataframe(data["labs"], width="stretch", hide_index=True)
    rest = {k: v for k, v in data.items() if k not in ("fields", "labs")}
    if rest.get("note"):
        st.info(rest.pop("note"))
    if rest.get("error"):
        st.error(rest.pop("error"))
    if rest:  # callers render this inside an expander, and Streamlit forbids nested expanders
        st.caption("Processing details")
        st.json(rest, expanded=False)


def _render_patient_upload(patient_id: int, lang: str, mode: str) -> None:
    """Upload and list documents belonging to the signed-in patient from a chat page."""
    from medassist.db import repository as repo
    from medassist.db.models import Document, DocumentKind
    from medassist.db.session import session_scope
    from medassist.documents import processing, storage

    allowed = ["pdf", "png", "jpg", "jpeg", "txt", "dcm"]
    max_mb = 25
    with st.expander(t("uploads", lang), expanded=False):
        with st.form(f"chat_upload_{mode}", clear_on_submit=True):
            kind = st.selectbox(t("upload_type", lang), [k.value for k in DocumentKind], key=f"chat_upload_kind_{mode}")
            uploaded = st.file_uploader(
                t("upload_file", lang), type=allowed, key=f"chat_upload_file_{mode}"
            )
            submitted = st.form_submit_button(t("upload_submit", lang))

        if submitted and uploaded is not None:
            data = uploaded.getvalue()
            if len(data) > max_mb * 1024 * 1024:
                st.error(t("upload_too_large", lang).format(max_mb=max_mb))
            else:
                saved = False
                with session_scope() as db, st.spinner(t("upload_processing", lang)):
                    patient = repo.get_patient(db, patient_id)
                    if patient is None:
                        st.error(t("upload_patient_missing", lang))
                    else:
                        content_type = uploaded.type or "application/octet-stream"
                        uri = storage.save(patient.patient_code, uploaded.name, data, content_type)
                        doc = Document(
                            patient_id=patient_id,
                            kind=DocumentKind(kind),
                            filename=uploaded.name,
                            content_type=content_type,
                            storage_uri=uri,
                        )
                        processing.process(doc, data)
                        db.add(doc)
                        saved = True
                if saved:
                    st.success(t("upload_success", lang).format(filename=uploaded.name))

    with session_scope() as db:
        documents = repo.list_documents(db, patient_id)
    if documents:
        with st.expander(t("uploaded_documents", lang), expanded=False):
            for document in documents:
                with st.container(border=True):
                    st.markdown(
                        f"**{document.uploaded_at:%Y-%m-%d} · {document.kind.value} · "
                        f"{document.filename} · {document.status.value}**"
                    )
                    render_document_data(document.extracted_data)
                    if document.extracted_text:
                        st.text_area(
                            "Extracted text", document.extracted_text[:5000], height=200,
                            disabled=True, key=f"chat_document_text_{mode}_{document.id}",
                        )


def _continue_in_ra_chat(patient_id: int, flags: dict, lang: str, key: str) -> None:
    """Button that opens a new RA conversation carrying the summary of what was said in the General chat."""
    from medassist.graphs.chat import open_ra_conversation

    if st.button(t("handoff_continue", lang), key=f"handoff-{key}", type="primary", icon=":material/arrow_forward:"):
        opened = st.session_state.setdefault("ra_handoffs", {})  # one RA conversation per handoff answer
        if key not in opened:
            opened[key] = open_ra_conversation(patient_id, flags.get("handoff_summary", ""), lang)
        st.session_state["conversation_id_ra"] = opened[key]
        st.switch_page("pages/2_RA_Specialist.py")


def render_flags(flags: dict | None, lang: str, key: str = "", patient_id: int | None = None) -> None:
    """Extras saved with an answer: hospital link, further reading and the RA handoff (shown on past answers too)."""
    flags = flags or {}
    if flags.get("emergency"):
        with st.container(border=True):
            st.markdown(f"**:material/local_hospital: {t('emergency_find_hospital_hint', lang)}**")
            try:
                st.page_link("pages/7_Hospitals.py", label=t("emergency_find_hospital", lang),
                             icon=":material/near_me:")
            except Exception:  # page registry unavailable (e.g. page rendered on its own); the hint above still shows
                pass
    if flags.get("further_reading"):
        with st.expander("🔗 " + ("قراءات إضافية" if lang.startswith("ar") else "Further reading")):
            for r in flags["further_reading"]:
                st.markdown(f"- [{r['title']}]({r['url']}) — {r['publisher']}")
    if flags.get("suggest_specialist") == "ra":
        with st.container(border=True):
            st.markdown(f"**:material/medical_information: {t('handoff_hint', lang)}**")
            try:
                if patient_id and key:
                    _continue_in_ra_chat(patient_id, flags, lang, key)
                else:
                    st.page_link("pages/2_RA_Specialist.py", label=t("ra_chat", lang))
            except Exception:  # page registry unavailable (e.g. page rendered on its own); the hint above still shows
                pass


def render_sources(sources: list[dict], lang: str) -> None:
    if not sources:
        return
    with st.expander(f"📚 {t('sources', lang)} ({len(sources)})"):
        for i, s in enumerate(sources, 1):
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


def _render_joint_map(conversation_id: int, lang: str) -> dict[str, list[str]]:
    """Render the RA-only clickable symptom map and return selected joint findings."""
    from streamlit_image_coordinates import streamlit_image_coordinates

    from medassist.joint_map import body_map, foot_map, hand_map, joint_label

    state_key = f"ra_joint_map_{conversation_id}"
    state = st.session_state.setdefault(state_key, {"marks": {}, "clicks": {}})
    marks: dict[str, list[str]] = state.setdefault("marks", {})
    clicks: dict[str, float] = state.setdefault("clicks", {})

    with st.expander(t("joint_map", lang), expanded=True):
        st.caption(t("joint_map_help", lang))
        mark_as = st.segmented_control(
            t("joint_map_mark_as", lang), ["tender", "swollen"],
            format_func=lambda value: t(f"joint_{value}", lang),
            key=f"ra_joint_map_mode_{conversation_id}", default="tender", width="stretch",
        )
        cols = st.columns([1, 1.45, 1.45])
        for column, region, renderer in (
            (cols[0], "body", body_map),
            (cols[1], "hands", hand_map),
            (cols[2], "feet", foot_map),
        ):
            with column:
                image, locations = renderer(marks, lang)
                value = streamlit_image_coordinates(
                    image,
                    width="content",
                    key=f"ra_joint_map_v2_{conversation_id}_{region}",
                    cursor="pointer",
                )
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
                            if mark_as in selected:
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
    """Chat UI shared by the General and RA pages."""
    from medassist.db import repository as repo
    from medassist.db.session import session_scope
    from medassist.graphs.chat import run_chat

    user = require_role(lang, Role.patient)
    chat_type = ChatType(mode)
    state_key = f"conversation_id_{mode}"

    with session_scope() as db:
        patient = repo.get_patient(db, user.patient_id)
        patient_code = patient.patient_code
        convs = [(c.id, f"{c.created_at:%Y-%m-%d %H:%M} · {c.title}") for c in repo.list_conversations(db, user.patient_id, chat_type)]
    own_ids = [c[0] for c in convs]
    if st.session_state.get(state_key) not in own_ids:  # only ever open this patient's own conversations
        st.session_state.pop(state_key, None)

    with st.sidebar:
        if st.button(t("new_chat", lang), icon=":material/add_comment:", type="primary", width="stretch") or (state_key not in st.session_state and not convs):
            with session_scope() as db:
                st.session_state[state_key] = repo.create_conversation(db, user.patient_id, chat_type).id
            st.rerun()
        if convs:
            ids = [c[0] for c in convs]
            current = st.session_state.get(state_key, ids[0])
            history_key = f"chat_history_choice_{mode}"
            st.session_state[history_key] = current if current in ids else ids[0]
            picked = st.selectbox(
                t("chat_history", lang), ids,
                index=ids.index(current) if current in ids else 0,
                format_func=dict(convs).get, key=history_key,
            )
            st.session_state[state_key] = picked

    conversation_id = st.session_state[state_key]
    st.caption(t("disclaimer", lang))
    if mode == "ra":  # test results and reports are uploaded in the RA chat only
        _render_patient_upload(user.patient_id, lang, mode)

    with session_scope() as db:
        messages = repo.recent_messages(db, conversation_id, 200)
        history = [(m.id, m.role, m.content, m.citations or [], m.flags or {}) for m in messages]

    for message_id, role, content, cites, flags in history:
        with st.chat_message(role):
            render_text(content, f"msg-{message_id}")
            if role == "assistant":
                render_sources(cites, lang)
                render_flags(flags, lang, key=f"msg-{message_id}", patient_id=user.patient_id)

    joint_marks = _render_joint_map(conversation_id, lang) if mode == "ra" else {}
    if prompt := st.chat_input(t("ask", lang)):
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
        chat_prompt = prompt + joint_context
        with st.chat_message("user"):
            render_text(prompt, "new-question")
            if joint_marks:
                st.caption(t("joint_map_attached", lang))
        with st.chat_message("assistant"):
            with st.spinner("…"):
                try:
                    result = run_chat(mode, user.patient_id, patient_code, conversation_id, chat_prompt)
                except Exception as exc:
                    st.error(f"Assistant unavailable: {exc}")
                    st.stop()
            render_text(result["answer"], "new-answer")
            render_sources(result.get("sources", []), lang)
            render_flags(result.get("flags", {}), lang)
        if not history:  # name the conversation after its first question
            with session_scope() as db:
                db.get(Conversation, conversation_id).title = prompt[:60]
        if joint_marks:
            st.session_state[f"ra_joint_map_{conversation_id}"] = {"marks": {}, "clicks": {}}
        if result.get("flags", {}).get("suggest_specialist"):
            st.rerun()  # redraw from saved history so the handoff button has a stable key and works on first click
