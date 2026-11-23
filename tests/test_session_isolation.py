"""One browser, several patients: nothing from one account may show up in, or be written to, another's chats."""
import uuid
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from medassist.auth import authenticate, register_patient
from medassist.db import repository as repo
from medassist.db.models import ChatType, Message
from medassist.db.session import init_db, session_scope
from medassist.graphs import chat

ROOT = Path(__file__).resolve().parents[1]
GENERAL_PAGE = str(next((ROOT / "pages").glob("1_*.py")))


def _patient(tag):
    with session_scope() as db:
        p = register_patient(db, f"{tag}{uuid.uuid4().hex}@x.test", "pw-123456", tag)
        db.flush()
        email = p.user.email
    with session_scope() as db:
        return authenticate(db, email, "pw-123456")


@pytest.fixture
def two_patients():
    init_db()
    a, b = _patient("Alice"), _patient("Bob")
    with session_scope() as db:
        conv = repo.create_conversation(db, a.patient_id, ChatType.general)
        repo.add_message(db, conv.id, "user", "ALICE-PRIVATE: I take methotrexate")
        repo.add_message(db, conv.id, "assistant", "Noted.")
        a_conv = conv.id
    return a, b, a_conv


def _texts(at):
    return " ".join(m.value for m in at.markdown)


def test_new_patient_never_sees_previous_patients_chat(two_patients):
    a, b, a_conv = two_patients
    at = AppTest.from_file(GENERAL_PAGE, default_timeout=60)
    # Same browser session: Alice's open conversation is still in session state when Bob is signed in.
    at.session_state["user"] = b
    at.session_state["conversation_id_general"] = a_conv
    at.run()
    assert not at.exception
    assert "ALICE-PRIVATE" not in _texts(at)
    with session_scope() as db:
        bobs = repo.list_conversations(db, b.patient_id, ChatType.general)
    assert len(bobs) == 1 and at.session_state["conversation_id_general"] == bobs[0].id


def test_patient_sees_own_history(two_patients):
    a, _, a_conv = two_patients
    at = AppTest.from_file(GENERAL_PAGE, default_timeout=60)
    at.session_state["user"] = a
    at.run()
    # Signing in opens a fresh chat; the earlier one is waiting in the history list.
    assert "ALICE-PRIVATE" not in _texts(at)
    assert at.session_state["conversation_id_general"] != a_conv
    at.sidebar.selectbox[0].select(a_conv).run()
    assert "ALICE-PRIVATE" in _texts(at)


def test_signing_in_reuses_an_empty_newest_chat(two_patients):
    a, _, _ = two_patients
    for _ in range(2):  # two visits without asking anything
        at = AppTest.from_file(GENERAL_PAGE, default_timeout=60)
        at.session_state["user"] = a
        at.run()
        assert not at.exception
    with session_scope() as db:
        assert len(repo.list_conversations(db, a.patient_id, ChatType.general)) == 2  # the old one and one blank


def _fake_run_chat(mode, patient_id, code, conv_id, prompt, images=None, user_flags=None):
    with session_scope() as db:
        um = repo.add_message(db, conv_id, "user", prompt, flags=user_flags or {})
        repo.add_message(db, conv_id, "assistant", f"Answer to {prompt}")
        return {"answer": f"Answer to {prompt}", "sources": [], "flags": {}, "user_message_id": um.id}


def test_open_chat_stays_open_until_the_patient_picks_another(two_patients, monkeypatch):
    """Three questions stay in one chat, even next to an older chat started in the same minute with the same title
    (the browser sends the history list's choice back as its label). Only a pick by the patient opens another chat."""
    a, _, a_conv = two_patients  # a_conv is still titled "New consultation", like the new chat
    monkeypatch.setattr(chat, "run_chat", _fake_run_chat)
    at = AppTest.from_file(GENERAL_PAGE, default_timeout=60)
    at.session_state["user"] = a
    at.run()
    open_conv = at.session_state["conversation_id_general"]
    labels = at.sidebar.selectbox[0].options
    assert len(set(labels)) == len(labels)  # every chat has its own label
    for question in ["first question", "second question", "third question"]:
        at.chat_input[0].set_value(question).run()
        assert not at.exception
        assert at.session_state["conversation_id_general"] == open_conv
        assert at.sidebar.selectbox[0].value == open_conv  # the list shows the open chat
    with session_scope() as db:
        assert len(repo.recent_messages(db, open_conv, 50)) == 6  # all three turns in the one chat
        assert len(repo.recent_messages(db, a_conv, 50)) == 2  # the other chat is untouched
    at.sidebar.selectbox[0].select(a_conv).run()  # a real pick still works
    assert at.session_state["conversation_id_general"] == a_conv
    assert "ALICE-PRIVATE" in _texts(at)
    at.chat_input[0].set_value("back in the old chat").run()  # and the picked chat stays open afterwards
    assert at.session_state["conversation_id_general"] == a_conv


def test_history_list_is_rebuilt_when_a_chat_title_changes(two_patients, monkeypatch):
    """The key behind the fix: before and after a chat's first question the list is a different widget."""
    a, _, _ = two_patients
    monkeypatch.setattr(chat, "run_chat", _fake_run_chat)
    at = AppTest.from_file(GENERAL_PAGE, default_timeout=60)
    at.session_state["user"] = a
    at.run()
    before = at.sidebar.selectbox[0].key
    at.chat_input[0].set_value("first question").run()
    at.run()  # the next run draws the list with the new title
    assert at.sidebar.selectbox[0].key != before


def test_chat_engine_refuses_someone_elses_conversation(two_patients, monkeypatch):
    a, b, a_conv = two_patients
    monkeypatch.setattr(chat, "get_chat_model", lambda temperature=None: (_ for _ in ()).throw(AssertionError))
    with pytest.raises(PermissionError):
        chat.run_chat("general", b.patient_id, "PT-BOB", a_conv, "Hello")
    with pytest.raises(PermissionError):  # right patient, wrong chat type
        chat.run_chat("ra", a.patient_id, "PT-A", a_conv, "Hello")
    with session_scope() as db:
        assert db.query(Message).filter(Message.conversation_id == a_conv).count() == 2  # nothing written


def test_sign_out_and_sign_in_clear_everything_but_language():
    from medassist import ui

    class FakeState(dict):
        pass

    state = FakeState(user="x", conversation_id_general=1, conversation_id_ra=2, ui_lang="ar", selected_patient=5)
    orig = ui.st.session_state
    try:
        ui.st.session_state = state
        ui.reset_user_state()
    finally:
        ui.st.session_state = orig
    assert state == {"ui_lang": "ar"}
