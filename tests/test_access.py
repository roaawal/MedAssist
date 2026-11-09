import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from medassist.auth import authenticate, can_access_patient, register_doctor, register_patient
from medassist.db import repository as repo
from medassist.db.models import Base, ChatType
from medassist.memory import parse_json_array


@pytest.fixture
def db():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with Session(engine) as s:
        yield s


def test_patient_code_and_login(db):
    p = register_patient(db, "A@x.test", "pw-123456", "A")
    assert p.patient_code.startswith("PT-")
    assert authenticate(db, "a@x.test", "pw-123456").patient_id == p.id
    assert authenticate(db, "a@x.test", "wrong") is None


def test_access_rules(db):
    p1 = register_patient(db, "p1@x.test", "pw-123456", "P1")
    p2 = register_patient(db, "p2@x.test", "pw-123456", "P2")
    d = register_doctor(db, "d@x.test", "pw-123456", "D", "Rheumatology")
    repo.assign_patient(db, d, p1)
    db.flush()

    doc_user = authenticate(db, "d@x.test", "pw-123456")
    pat_user = authenticate(db, "p1@x.test", "pw-123456")
    assert can_access_patient(db, doc_user, p1.id)
    assert not can_access_patient(db, doc_user, p2.id)
    assert can_access_patient(db, pat_user, p1.id)
    assert not can_access_patient(db, pat_user, p2.id)


def test_memory_dedup_and_messages(db):
    p = register_patient(db, "m@x.test", "pw-123456", "M")
    conv = repo.create_conversation(db, p.id, ChatType.ra)
    repo.add_memories(db, p.id, [{"fact": "Takes methotrexate weekly", "category": "medication"}], conv.id)
    repo.add_memories(db, p.id, [{"fact": "takes methotrexate weekly"}], conv.id)
    db.flush()
    assert len(repo.recent_memories(db, p.id, 10)) == 1

    repo.add_message(db, conv.id, "user", "hi")
    repo.add_message(db, conv.id, "assistant", "hello", citations=[{"title": "x"}])
    assert [m.role for m in repo.recent_messages(db, conv.id, 10)] == ["user", "assistant"]


def test_parse_json_array():
    assert parse_json_array('Sure: [{"fact": "RF positive", "category": "lab"}]') == [
        {"fact": "RF positive", "category": "lab"}
    ]
    assert parse_json_array("nothing") == []
