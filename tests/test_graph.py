"""End-to-end graph run with a fake LLM and stubbed retrieval (no network)."""
import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from medassist.auth import register_patient
from medassist.db import repository as repo
from medassist.db.models import ChatType
from medassist.db.session import init_db, session_scope
from medassist.graphs import chat
from medassist.rag.retriever import Source


@pytest.fixture
def patient():
    init_db()
    with session_scope() as db:
        p = register_patient(db, f"g{id(object())}@x.test", "pw-123456", "G")
        conv = repo.create_conversation(db, p.id, ChatType.general)
        return p.id, p.patient_code, conv.id


def _fake(responses):
    model = FakeListChatModel(responses=responses)
    return lambda temperature=None: model


def test_general_turn_with_specialist_hint(monkeypatch, patient):
    pid, code, cid = patient
    monkeypatch.setattr(chat, "get_chat_model", _fake([
        "Morning stiffness can be a sign of inflammation [1].",
        '[{"fact": "Morning stiffness in both hands for 2 months", "category": "symptom"}]',
    ]))
    monkeypatch.setattr(chat, "retrieve", lambda kb, q, k=5: [Source(title="RA overview", snippet="...")])
    monkeypatch.setattr(chat, "web_search", lambda q: [])

    out = chat.run_chat("general", pid, code, cid,
                        "I have morning stiffness and swollen knuckles on both hands for 2 months")
    assert "inflammation" in out["answer"]
    assert out["flags"].get("suggest_specialist") == "ra"
    assert out["sources"][0]["title"] == "RA overview"

    with session_scope() as db:
        assert [m.role for m in repo.recent_messages(db, cid, 10)] == ["user", "assistant"]
        assert repo.recent_memories(db, pid, 10)[0].category == "symptom"


def test_emergency_short_circuits(monkeypatch, patient):
    pid, code, cid = patient
    monkeypatch.setattr(chat, "get_chat_model", _fake(["[]"]))

    def boom(*a, **k):
        raise AssertionError("retrieval must not run during an emergency")

    monkeypatch.setattr(chat, "retrieve", boom)
    out = chat.run_chat("general", pid, code, cid, "عندي ألم في الصدر ومش قادر اتنفس")
    assert out["flags"]["emergency"] is True
    assert "123" in out["answer"]
