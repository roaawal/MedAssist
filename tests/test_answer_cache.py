"""Per-patient answer cache (answer_cache.py) through the chat graph, with a fake LLM and fake embeddings."""
import json
import uuid

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from medassist import answer_cache
from medassist.auth import register_patient
from medassist.db import repository as repo
from medassist.db.models import ChatType
from medassist.db.session import init_db, session_scope
from medassist.graphs import chat
from medassist.rag.retriever import Source


class FakeEmbeddings:
    """Queries with the same first word point the same way (similar); different first words are orthogonal."""

    words: dict[str, int] = {}

    def embed_query(self, text):
        first = (text.split() or [""])[0]
        vec = [0.0] * 64
        vec[self.words.setdefault(first, len(self.words) % 64)] = 1.0
        return vec


def _new_patient():
    with session_scope() as db:
        p = register_patient(db, f"c{uuid.uuid4().hex[:10]}@x.test", "pw-123456", "C")
        conv = repo.create_conversation(db, p.id, ChatType.general)
        return p.id, p.patient_code, conv.id


@pytest.fixture
def setup(monkeypatch):
    init_db()
    monkeypatch.setattr(chat.get_settings(), "answer_cache_enabled", True)  # whatever .env says
    monkeypatch.setattr("medassist.llm.get_embeddings", lambda: FakeEmbeddings())
    calls = {"retrieve": 0}

    def fake_retrieve(kb, q, k=5):
        calls["retrieve"] += 1
        return [Source(title="Cold care", snippet="Rest and fluids.")]

    monkeypatch.setattr(chat, "retrieve", fake_retrieve)
    monkeypatch.setattr(chat, "web_search", lambda q: [])
    return calls


def _script(monkeypatch, replies):
    model = FakeListChatModel(responses=replies)
    monkeypatch.setattr(chat, "get_chat_model", lambda temperature=None: model)


def _triage(route, query):
    return json.dumps({"route": route, "ra_cues": [], "search_query": query, "summary": ""})


def test_same_question_is_answered_from_the_cache(monkeypatch, setup):
    pid, code, cid = _new_patient()
    _script(monkeypatch, [_triage("self_care", "common cold home care"), "Rest and fluids help [1].", "[]"])
    first = chat.run_chat("general", pid, code, cid, "What helps a cold?")
    assert "cached" not in first["flags"] and setup["retrieve"] == 1

    # Second time: only the triage call is made; no search, no generation, no memory extraction.
    _script(monkeypatch, [_triage("self_care", "Common cold: home care?")])
    second = chat.run_chat("general", pid, code, cid, "what helps a cold")
    assert second["answer"] == "Rest and fluids help [1]."
    assert second["flags"]["cached"]["similarity"] == 1.0
    assert setup["retrieve"] == 1
    with session_scope() as db:  # still saved in the conversation like any answer
        assert [m.role for m in repo.recent_messages(db, cid, 10)] == ["user", "assistant", "user", "assistant"]


def test_similar_question_hits_and_different_one_misses(monkeypatch, setup):
    pid, code, cid = _new_patient()
    _script(monkeypatch, [_triage("self_care", "cold remedies at home"), "Fluids.", "[]"])
    chat.run_chat("general", pid, code, cid, "cold remedies?")
    _script(monkeypatch, [_triage("self_care", "cold remedies for adults")])
    assert chat.run_chat("general", pid, code, cid, "cold remedies for adults?")["flags"].get("cached")
    _script(monkeypatch, [_triage("self_care", "migraine triggers"), "Sleep and stress.", "[]"])
    out = chat.run_chat("general", pid, code, cid, "what triggers migraine?")
    assert out["answer"] == "Sleep and stress." and "cached" not in out["flags"]


def test_cache_is_per_patient(monkeypatch, setup):
    a, b = _new_patient(), _new_patient()
    _script(monkeypatch, [_triage("self_care", "common cold home care"), "Answer for A.", "[]"])
    chat.run_chat("general", *a, "What helps a cold?")
    _script(monkeypatch, [_triage("self_care", "common cold home care"), "Answer for B.", "[]"])
    out = chat.run_chat("general", *b, "What helps a cold?")
    assert out["answer"] == "Answer for B." and "cached" not in out["flags"]


def test_changed_medical_history_means_a_fresh_answer(monkeypatch, setup):
    pid, code, cid = _new_patient()
    _script(monkeypatch, [_triage("self_care", "ibuprofen for pain"), "Ibuprofen can help.", "[]"])
    chat.run_chat("general", pid, code, cid, "Can I take ibuprofen?")
    with session_scope() as db:
        repo.add_history(db, pid, "condition", "stomach ulcer")
    _script(monkeypatch, [_triage("self_care", "ibuprofen for pain"), "Avoid it with an ulcer.", "[]"])
    out = chat.run_chat("general", pid, code, cid, "Can I take ibuprofen?")
    assert out["answer"] == "Avoid it with an ulcer." and "cached" not in out["flags"]


@pytest.mark.parametrize("route", ["see_doctor", "ra_possible"])
def test_symptom_turns_are_never_cached(monkeypatch, setup, route):
    pid, code, cid = _new_patient()
    for answer in ("First.", "Second."):
        replies = [_triage(route, "sore knee three days"), answer]
        _script(monkeypatch, replies + (["[]"] * 2))
        out = chat.run_chat("general", pid, code, cid, "My knee has been sore for three days")
        assert out["answer"] == answer and "cached" not in out["flags"]


def test_emergency_is_never_answered_from_the_cache(monkeypatch, setup):
    pid, code, cid = _new_patient()
    _script(monkeypatch, [_triage("self_care", "chest pain"), "Some info.", "[]"])
    chat.run_chat("general", pid, code, cid, "chest pain causes")
    _script(monkeypatch, [_triage("emergency", "chest pain"), "Call now.", "[]"])
    out = chat.run_chat("general", pid, code, cid, "crushing chest pain spreading to my arm")
    assert out["flags"].get("emergency") and "cached" not in out["flags"]


def test_disabled_cache_and_clear(monkeypatch, setup):
    pid, code, cid = _new_patient()
    _script(monkeypatch, [_triage("self_care", "common cold home care"), "One.", "[]"])
    chat.run_chat("general", pid, code, cid, "What helps a cold?")
    assert answer_cache.clear(pid) == 1
    _script(monkeypatch, [_triage("self_care", "common cold home care"), "Two.", "[]"])
    assert chat.run_chat("general", pid, code, cid, "What helps a cold?")["answer"] == "Two."

    monkeypatch.setattr(chat.get_settings(), "answer_cache_enabled", False)
    _script(monkeypatch, [_triage("self_care", "common cold home care"), "Three.", "[]"])
    assert chat.run_chat("general", pid, code, cid, "What helps a cold?")["answer"] == "Three."


def test_new_fact_from_another_chat_means_a_fresh_answer(monkeypatch, setup):
    pid, code, cid = _new_patient()
    _script(monkeypatch, [_triage("self_care", "ibuprofen for pain"), "Ibuprofen can help.", "[]"])
    chat.run_chat("general", pid, code, cid, "Can I take ibuprofen?")
    with session_scope() as db:  # told in another chat, saved as long-term memory (not in the profile)
        other = repo.create_conversation(db, pid, ChatType.general).id
        repo.add_memories(db, pid, [{"fact": "Patient is pregnant", "category": "condition"}], other)
    _script(monkeypatch, [_triage("self_care", "ibuprofen for pain"), "Not in pregnancy.", "[]"])
    out = chat.run_chat("general", pid, code, cid, "Can I take ibuprofen?")
    assert out["answer"] == "Not in pregnancy." and "cached" not in out["flags"]


def test_facts_from_the_answer_itself_do_not_stop_a_later_hit(monkeypatch, setup):
    pid, code, cid = _new_patient()
    fact = json.dumps([{"fact": "Patient asked about cold remedies", "category": "general"}])
    _script(monkeypatch, [_triage("self_care", "common cold home care"), "Rest and fluids.", fact])
    chat.run_chat("general", pid, code, cid, "What helps a cold?")
    _script(monkeypatch, [_triage("self_care", "common cold home care")])
    assert chat.run_chat("general", pid, code, cid, "What helps a cold?")["flags"].get("cached")
