"""The lung cancer specialist chat: routing, handoff, reports, sources and the chemotherapy-fever safety net."""
import json
import uuid

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from medassist.auth import register_patient
from medassist.db import repository as repo
from medassist.db.models import ChatType
from medassist.db.session import init_db, session_scope
from medassist.graphs import chat, prompts
from medassist.rag.retriever import Source
from medassist.safety import screen_emergency


@pytest.fixture
def patient():
    init_db()
    with session_scope() as db:
        p = register_patient(db, f"l{uuid.uuid4().hex[:10]}@x.test", "pw-123456", "L")
        conv = repo.create_conversation(db, p.id, ChatType.general)
        return p.id, p.patient_code, conv.id


def _fake(responses):
    model = FakeListChatModel(responses=responses)
    return lambda temperature=None: model


def _triage(route, query="q", summary=""):
    return json.dumps({"route": route, "ra_cues": [], "search_query": query, "summary": summary})


def _no_search(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("no search may run on this route")

    monkeypatch.setattr(chat, "retrieve", boom)
    monkeypatch.setattr(chat, "web_search", boom)


def test_lung_routes_are_triage_routes_but_not_eval_routes():
    assert {"lung", "lung_possible"} <= set(prompts.TRIAGE_ROUTES)
    assert prompts.ROUTES == ("emergency", "ra", "ra_possible", "see_doctor", "self_care")  # eval set unchanged


def test_diagnosed_patient_is_handed_off_to_the_lung_chat(monkeypatch, patient):
    pid, code, cid = patient
    monkeypatch.setattr(chat, "get_chat_model", _fake([
        _triage("lung", summary="Adenocarcinoma of the lung, EGFR positive, starting osimertinib."), "[]"]))
    _no_search(monkeypatch)

    out = chat.run_chat("general", pid, code, cid, "I was diagnosed with lung adenocarcinoma, EGFR positive")
    assert out["answer"] == chat.LUNG_HANDOFF_MESSAGES["en"]
    assert "not a diagnosis" in out["answer"]
    assert out["flags"]["suggest_specialist"] == "lung" and out["flags"]["route"] == "lung"
    assert out["flags"]["handoff_summary"].startswith("Adenocarcinoma")


def test_suspicious_symptoms_get_screening_questions_not_a_handoff(monkeypatch, patient):
    pid, code, cid = patient
    seen = []

    class Model:
        def __init__(self, replies):
            self.replies = list(replies)

        def invoke(self, msgs, config=None):
            seen.append(msgs[0].content)
            return type("R", (), {"content": self.replies.pop(0)})()

    model = Model([_triage("lung_possible"), "How long has the cough lasted? Do you smoke?", "[]"])
    monkeypatch.setattr(chat, "get_chat_model", lambda temperature=None: model)
    _no_search(monkeypatch)

    out = chat.run_chat("general", pid, code, cid, "I've been coughing for a month and I smoke")
    assert out["flags"]["route"] == "lung_possible" and "suggest_specialist" not in out["flags"]
    assert "Do NOT say or imply that they have" in seen[1]  # the lung screening note reached the answer prompt


def test_each_specialty_is_offered_once_independently(monkeypatch, patient):
    """An RA handoff earlier in the conversation must not stop a later lung handoff, and vice versa."""
    pid, code, cid = patient
    _no_search(monkeypatch)
    monkeypatch.setattr(chat, "get_chat_model", _fake([_triage("ra"), "[]"]))
    assert chat.run_chat("general", pid, code, cid, "I have RA")["flags"]["suggest_specialist"] == "ra"
    monkeypatch.setattr(chat, "get_chat_model", _fake([_triage("lung"), "[]"]))
    assert chat.run_chat("general", pid, code, cid, "and a lung nodule on CT")["flags"]["suggest_specialist"] == "lung"

    monkeypatch.setattr(chat, "get_chat_model", _fake([_triage("lung"), "Here is what a nodule means [1].", "[]"]))
    monkeypatch.setattr(chat, "retrieve", lambda kb, q, k=5: [Source(title="NCI", snippet="..."),
                                                               Source(title="NCI 2", snippet="...")])
    out = chat.run_chat("general", pid, code, cid, "what does the nodule mean?")
    assert "suggest_specialist" not in out["flags"]  # already offered: answered here instead


def test_lung_chat_answers_from_the_lung_knowledge_base(monkeypatch, patient):
    pid, code, _ = patient
    with session_scope() as db:
        cid = repo.create_conversation(db, pid, ChatType.lung).id
    kbs, prompts_seen = [], []

    class Model:
        def __init__(self, replies):
            self.replies = list(replies)

        def invoke(self, msgs, config=None):
            prompts_seen.append(msgs[0].content)
            return type("R", (), {"content": self.replies.pop(0)})()

    model = Model([_triage("lung", query="osimertinib side effects"), "Diarrhoea and rash are common [1].", "[]"])
    monkeypatch.setattr(chat, "get_chat_model", lambda temperature=None: model)
    monkeypatch.setattr(chat, "retrieve", lambda kb, q, k=5: kbs.append(kb) or [
        Source(title="Osimertinib label", snippet="..."), Source(title="NCI", snippet="...")])
    monkeypatch.setattr(chat, "web_search", lambda q: [])
    monkeypatch.setattr(chat, "_further_reading", lambda specialty="", limit=4: [{"specialty": specialty}])

    out = chat.run_chat("lung", pid, code, cid, "what are the side effects of Tagrisso?")
    assert kbs == ["lung"]
    assert "suggest_specialist" not in out["flags"]
    assert out["flags"]["further_reading"] == [{"specialty": "lung_cancer"}]
    assert "Lung Cancer Specialist" in prompts_seen[1]
    assert "osimertinib" in prompts_seen[0]  # the brand name was mapped for triage


def test_lung_chat_sees_report_text_and_general_does_not(patient):
    pid, _, cid = patient
    from medassist.db.models import Document, DocumentKind

    with session_scope() as db:
        db.add(Document(patient_id=pid, filename="pathology.pdf", content_type="application/pdf", storage_uri="x",
                        kind=DocumentKind.other, extracted_text="Adenocarcinoma. EGFR exon 19 deletion detected."))
        lung_id = repo.create_conversation(db, pid, ChatType.lung).id
    general = chat.load_context({"mode": "general", "patient_id": pid, "conversation_id": cid})
    lung = chat.load_context({"mode": "lung", "patient_id": pid, "conversation_id": lung_id})
    assert general["patient_docs"] == []
    assert any("EGFR exon 19 deletion" in d for d in lung["patient_docs"])


def test_handoff_opens_a_lung_conversation_with_the_summary(patient):
    pid, _, _ = patient
    new_id = chat.open_specialist_conversation("lung", pid, "Lung nodule on CT, biopsy next week.", "en")
    with session_scope() as db:
        conv = db.get(chat.Conversation, new_id)
        assert conv.chat_type == ChatType.lung and conv.patient_id == pid
        assert "Lung nodule on CT" in repo.recent_messages(db, new_id, 5)[0].content
    arabic_id = chat.open_specialist_conversation("lung", pid, "", "ar")
    with session_scope() as db:
        assert "سرطان الرئة" in repo.recent_messages(db, arabic_id, 5)[0].content


def test_a_lung_conversation_cannot_be_used_from_another_chat(monkeypatch, patient):
    pid, code, _ = patient
    with session_scope() as db:
        lung_id = repo.create_conversation(db, pid, ChatType.lung).id
    with pytest.raises(PermissionError):
        chat.run_chat("ra", pid, code, lung_id, "hello")


@pytest.mark.parametrize("text", [
    "I'm on chemo and I have a fever of 38.5",
    "had my chemotherapy last week, now shivering",
    "fever since yesterday, I'm having chemo for lung cancer",
    "باخد كيماوي وعندي سخونية",
    "عندي حرارة بعد جرعة الكيماوي",
])
def test_fever_during_chemotherapy_is_an_emergency(text):
    result = screen_emergency(text)
    assert result.is_emergency and "cancer_treatment" in result.categories


@pytest.mark.parametrize("text", ["what is chemotherapy?", "how long does chemo take", "I have a fever and a cold"])
def test_chemo_or_fever_alone_is_not_the_chemo_emergency(text):
    assert "cancer_treatment" not in screen_emergency(text).categories


def test_lung_registry_loads_with_unique_codes():
    from medassist.kb.registry import load_all_registries, load_registry, registry_files
    from medassist.db.models import ReusePolicy

    files = [f.name for f in registry_files()]
    assert "lung_cancer_sources.csv" in files and "ra_sources.csv" in files
    lung = load_registry(next(f for f in registry_files() if f.name == "lung_cancer_sources.csv"))
    assert lung and all(s.specialty == "lung_cancer" for s in lung)
    assert {s.reuse_policy for s in lung} == {ReusePolicy.ingest, ReusePolicy.ingest_after_review,
                                             ReusePolicy.link_only}
    codes = [s.code for s in load_all_registries()]
    assert len(codes) == len(set(codes))
