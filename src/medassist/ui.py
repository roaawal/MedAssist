"""Shared Streamlit helpers: session, language/RTL, role guards, chat renderer."""
from __future__ import annotations

import streamlit as st

from medassist.auth import CurrentUser
from medassist.db.models import ChatType, Conversation, Role
from medassist.db.session import init_db
from medassist.i18n import is_rtl, t


@st.cache_resource(show_spinner=False)
def _init_db_once() -> bool:
    from medassist.observability import init_telemetry

    init_telemetry("web")  # once per Streamlit process; no-op without APPLICATIONINSIGHTS_CONNECTION_STRING
    init_db()
    return True


def setup_page(title_key: str) -> str:
    """Common page setup. Returns UI language ('en' | 'ar')."""
    # set_page_config must be the very first Streamlit command on the page.
    st.set_page_config(page_title=t(title_key, "en"), page_icon="🩺", layout="wide")
    _init_db_once()
    lang = st.session_state.setdefault("ui_lang", "en")
    with st.sidebar:
        choice = st.radio("Language / اللغة", ["English", "العربية"], index=0 if lang == "en" else 1, horizontal=True)
        lang = "en" if choice == "English" else "ar"
        st.session_state["ui_lang"] = lang
        user = current_user()
        if user:
            st.caption(f"👤 {user.full_name} · {user.role.value}")
            if st.button(t("logout", lang)):
                reset_user_state()
                st.rerun()
    if is_rtl(lang):
        st.markdown(
            "<style>.stMarkdown, .stChatMessage, .stTextInput, .stTextArea {direction: rtl; text-align: right;}</style>",
            unsafe_allow_html=True,
        )
    st.title(t(title_key, lang))
    return lang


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
        st.dataframe(data["fields"], use_container_width=True, hide_index=True)
    if data.get("labs"):
        st.caption("Lab results")
        st.dataframe(data["labs"], use_container_width=True, hide_index=True)
    rest = {k: v for k, v in data.items() if k not in ("fields", "labs")}
    if rest.get("note"):
        st.info(rest.pop("note"))
    if rest.get("error"):
        st.error(rest.pop("error"))
    if rest:  # callers render this inside an expander, and Streamlit forbids nested expanders
        st.caption("Processing details")
        st.json(rest, expanded=False)


def render_flags(flags: dict | None, lang: str) -> None:
    """Extras saved with an answer: further-reading links and the RA-chat suggestion (shown on past answers too)."""
    flags = flags or {}
    if flags.get("further_reading"):
        with st.expander("🔗 " + ("قراءات إضافية" if lang.startswith("ar") else "Further reading")):
            for r in flags["further_reading"]:
                st.markdown(f"- [{r['title']}]({r['url']}) — {r['publisher']}")
    if flags.get("suggest_specialist") == "ra":
        st.info("🦴 " + ("جرّب محادثة أخصائي الروماتويد" if lang.startswith("ar") else
                         "Consider continuing in the Rheumatoid Arthritis Specialist chat."))
        try:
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
        if st.button(f"➕ {t('new_chat', lang)}", use_container_width=True) or (state_key not in st.session_state and not convs):
            with session_scope() as db:
                st.session_state[state_key] = repo.create_conversation(db, user.patient_id, chat_type).id
            st.rerun()
        if convs:
            ids = [c[0] for c in convs]
            current = st.session_state.get(state_key, ids[0])
            picked = st.radio("History", ids, index=ids.index(current) if current in ids else 0,
                              format_func=dict(convs).get)
            st.session_state[state_key] = picked

    conversation_id = st.session_state[state_key]
    st.caption(t("disclaimer", lang))

    with session_scope() as db:
        messages = repo.recent_messages(db, conversation_id, 200)
        history = [(m.role, m.content, m.citations or [], m.flags or {}) for m in messages]

    for role, content, cites, flags in history:
        with st.chat_message(role):
            st.markdown(content)
            if role == "assistant":
                render_sources(cites, lang)
                render_flags(flags, lang)

    if prompt := st.chat_input(t("ask", lang)):
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("…"):
                try:
                    result = run_chat(mode, user.patient_id, patient_code, conversation_id, prompt)
                except Exception as exc:
                    st.error(f"Assistant unavailable: {exc}")
                    st.stop()
            st.markdown(result["answer"])
            render_sources(result.get("sources", []), lang)
            render_flags(result.get("flags", {}), lang)
        if not history:  # name the conversation after its first question
            with session_scope() as db:
                db.get(Conversation, conversation_id).title = prompt[:60]
