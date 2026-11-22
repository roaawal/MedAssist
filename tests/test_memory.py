"""Long-term memory: key facts always reach the model, facts carry dates, and facts can be retired."""
import json
import uuid
from datetime import timedelta

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import Session

from medassist import memory as ltm
from medassist.auth import register_patient
from medassist.db import repository as repo
from medassist.db.models import Base, ChatType, PatientMemory, utcnow
from medassist.db.session import _add_new_columns, init_db, session_scope
from medassist.graphs import chat


@pytest.fixture
def db():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with Session(engine) as s:
        yield s


def _patient(db, tag="m"):
    p = register_patient(db, f"{tag}{uuid.uuid4().hex[:8]}@x.test", "pw-123456", tag)
    db.flush()
    return p


def test_parse_extraction_reads_object_and_old_array():
    facts, outdated = ltm.parse_extraction(
        'Sure: {"facts": [{"fact": "Stopped methotrexate", "category": "medication"}], "outdated": [2, "x", true]}')
    assert facts == [{"fact": "Stopped methotrexate", "category": "medication"}] and outdated == [2]
    assert ltm.parse_extraction('[{"fact": "RF positive", "category": "lab"}]') == (
        [{"fact": "RF positive", "category": "lab"}], [])
    assert ltm.parse_extraction("[{\"fact\": \"a\"}, {\"fact\": \"b\"}]")[0] == [{"fact": "a"}, {"fact": "b"}]
    assert ltm.parse_extraction("nothing") == ([], [])


def test_extract_facts_maps_numbers_to_known_facts():
    model = FakeListChatModel(responses=[json.dumps({"facts": [], "outdated": [2, 9, 0]})])
    facts, outdated = ltm.extract_facts(model, "I stopped it", "OK", known=["a", "b", "c"])
    assert facts == [] and outdated == [1]  # number 2 → index 1; out-of-range numbers are ignored


def test_old_allergy_still_reaches_the_model(db):
    p = _patient(db)
    old = utcnow() - timedelta(days=400)
    db.add(PatientMemory(patient_id=p.id, fact="Allergic to penicillin", category="allergy", created_at=old))
    for i in range(20):
        db.add(PatientMemory(patient_id=p.id, fact=f"symptom {i}", category="symptom"))
    db.flush()
    rows = repo.memories_for_prompt(db, p.id, 15, ltm.KEY_CATEGORIES)
    assert rows[0].fact == "Allergic to penicillin"
    assert len(rows) == 16  # the allergy, then the 15 newest others
    assert "noted" in ltm.describe(rows[0].fact, rows[0].category, rows[0].created_at)


def test_retired_facts_leave_the_prompt_and_can_come_back(db):
    p, other = _patient(db, "a"), _patient(db, "b")
    repo.add_memories(db, p.id, [{"fact": "Takes methotrexate weekly", "category": "medication"}], None)
    repo.add_memories(db, other.id, [{"fact": "Takes methotrexate weekly", "category": "medication"}], None)
    db.flush()
    mine = repo.recent_memories(db, p.id, 10)[0]
    theirs = repo.recent_memories(db, other.id, 10)[0]

    assert repo.mark_memories_outdated(db, p.id, [mine.id, theirs.id]) == 1  # never another patient's fact
    db.flush()
    assert repo.memories_for_prompt(db, p.id, 15, ltm.KEY_CATEGORIES) == []
    assert [m.fact for m in repo.recent_memories(db, p.id, 10, outdated=True)] == ["Takes methotrexate weekly"]
    assert repo.recent_memories(db, other.id, 10)[0].outdated_at is None

    repo.add_memories(db, p.id, [{"fact": "takes methotrexate weekly", "category": "medication"}], None)
    db.flush()
    assert len(repo.recent_memories(db, p.id, 10)) == 1  # brought back, not duplicated
    assert repo.recent_memories(db, p.id, 10, outdated=True) == []


def test_chat_turn_retires_what_the_patient_says_changed(monkeypatch):
    init_db()
    with session_scope() as db:
        p = register_patient(db, f"r{uuid.uuid4().hex[:8]}@x.test", "pw-123456", "R")
        conv = repo.create_conversation(db, p.id, ChatType.general)
        repo.add_memories(db, p.id, [{"fact": "Takes methotrexate weekly", "category": "medication"}], conv.id)
        pid, code, cid = p.id, p.patient_code, conv.id
    model = FakeListChatModel(responses=[
        json.dumps({"route": "ra", "ra_cues": [], "search_query": "q", "summary": ""}),
        json.dumps({"facts": [{"fact": "Stopped methotrexate because of nausea", "category": "medication"}],
                    "outdated": [1]}),
    ])
    monkeypatch.setattr(chat, "get_chat_model", lambda temperature=None: model)
    chat.run_chat("general", pid, code, cid, "I stopped my methotrexate, it made me sick")
    with session_scope() as db:
        assert [m.fact for m in repo.recent_memories(db, pid, 10)] == ["Stopped methotrexate because of nausea"]
        assert [m.fact for m in repo.recent_memories(db, pid, 10, outdated=True)] == ["Takes methotrexate weekly"]


def test_existing_database_gets_the_new_column():
    engine = create_engine("sqlite://")
    with engine.begin() as conn:  # a patient_memories table from before the column existed
        conn.execute(text("CREATE TABLE patient_memories (id INTEGER PRIMARY KEY, patient_id INTEGER, fact TEXT, "
                          "category VARCHAR(64), source_conversation_id INTEGER, created_at TIMESTAMP)"))
    _add_new_columns(engine)
    _add_new_columns(engine)  # safe to run on every start
    assert "outdated_at" in {c["name"] for c in inspect(engine).get_columns("patient_memories")}


def test_answer_does_not_wait_for_the_memory_step(monkeypatch):
    """With the background worker on, run_chat returns while the memory model call is still running."""
    import threading
    from types import SimpleNamespace

    from medassist.config import get_settings

    monkeypatch.setattr(get_settings(), "memory_in_background", True)
    init_db()
    with session_scope() as db:
        p = register_patient(db, f"w{uuid.uuid4().hex[:8]}@x.test", "pw-123456", "W")
        conv = repo.create_conversation(db, p.id, ChatType.general)
        pid, code, cid = p.id, p.patient_code, conv.id
    release = threading.Event()
    replies = iter([json.dumps({"route": "ra", "ra_cues": [], "search_query": "q", "summary": ""}),
                    json.dumps({"facts": [{"fact": "Has swollen knuckles", "category": "symptom"}], "outdated": []})])

    class SlowMemoryModel:
        def invoke(self, messages, config=None):
            reply = next(replies)
            if '"facts"' in reply:  # the memory call: hold it until the test has seen the answer
                assert release.wait(10)
            return SimpleNamespace(content=reply)

    monkeypatch.setattr(chat, "get_chat_model", lambda temperature=None: SlowMemoryModel())
    out = chat.run_chat("general", pid, code, cid, "my knuckles are swollen")
    assert out["answer"]  # back already, while the memory call is still blocked
    with session_scope() as db:
        assert repo.recent_memories(db, pid, 10) == []
        assert len(repo.recent_messages(db, cid, 10)) == 2  # the chat itself is saved before the answer returns
    release.set()
    chat.wait_for_background()
    with session_scope() as db:
        assert [m.fact for m in repo.recent_memories(db, pid, 10)] == ["Has swollen knuckles"]
