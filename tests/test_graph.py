"""End-to-end graph runs with a fake LLM and stubbed retrieval (no network)."""
import json
import uuid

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
        p = register_patient(db, f"g{uuid.uuid4().hex[:10]}@x.test", "pw-123456", "G")
        conv = repo.create_conversation(db, p.id, ChatType.general)
        return p.id, p.patient_code, conv.id


def _fake(responses):
    model = FakeListChatModel(responses=responses)
    return lambda temperature=None: model


def _triage(route, cues=(), query="q", summary=""):
    return json.dumps({"route": route, "ra_cues": list(cues), "search_query": query, "summary": summary})


def _no_search(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("no search may run on this route")

    monkeypatch.setattr(chat, "retrieve", boom)
    monkeypatch.setattr(chat, "web_search", boom)


def test_small_illness_is_answered_with_web_search(monkeypatch, patient):
    pid, code, cid = patient
    monkeypatch.setattr(chat, "get_chat_model", _fake([
        _triage("self_care", query="common cold home care"), "Rest and fluids help a cold [1].", "[]"]))
    searched = []
    monkeypatch.setattr(chat, "retrieve", lambda kb, q, k=5: [Source(title="Common cold", snippet="...")])
    monkeypatch.setattr(chat, "web_search", lambda q: searched.append(q) or [])

    out = chat.run_chat("general", pid, code, cid, "I have a cold, what helps?")
    assert "Rest and fluids" in out["answer"]
    assert searched == ["common cold home care"]
    assert out["flags"]["route"] == "self_care" and "suggest_specialist" not in out["flags"]


def test_ra_symptoms_hand_off_without_answering_or_searching(monkeypatch, patient):
    pid, code, cid = patient
    monkeypatch.setattr(chat, "get_chat_model", _fake([
        _triage("ra", ["morning_stiffness_30min", "small_joint_swelling", "symmetric_joints"],
                summary="Stiff, swollen fingers on both hands every morning for 2 months."),
        '[{"fact": "Morning stiffness in both hands for 2 months", "category": "symptom"}]',
    ]))
    _no_search(monkeypatch)

    out = chat.run_chat("general", pid, code, cid, "my fingers are stiff in the morning and swollen, both hands")
    assert out["answer"] == chat.HANDOFF_MESSAGES["en"]
    assert out["sources"] == []
    assert out["flags"]["suggest_specialist"] == "ra"
    assert out["flags"]["handoff_summary"].startswith("Stiff, swollen fingers")
    assert out["flags"]["language"] == "en"
    with session_scope() as db:
        assert [m.role for m in repo.recent_messages(db, cid, 10)] == ["user", "assistant"]
        assert repo.recent_memories(db, pid, 10)[0].category == "symptom"


def test_patient_with_ra_hands_off_in_their_language(monkeypatch, patient):
    pid, code, cid = patient
    monkeypatch.setattr(chat, "get_chat_model", _fake([_triage("ra"), "[]"]))
    _no_search(monkeypatch)
    out = chat.run_chat("general", pid, code, cid, "دكتور الروماتيزم كتبلي ميثوتركسات، اخده ازاي؟")
    assert out["answer"] in (chat.HANDOFF_MESSAGES["ar"], chat.HANDOFF_MESSAGES["ar-eg"])


@pytest.mark.parametrize("question", ["what is methotrexate?", "what is rheumatoid factor?",
                                      "what is rheumatoid arthritis?"])
def test_knowledge_questions_about_ra_are_answered_in_general(monkeypatch, patient, question):
    """Even if the model fails, disease, test and medicine names alone never trigger the handoff."""
    pid, code, cid = patient
    monkeypatch.setattr(chat, "get_chat_model", _fake(["not json", "It is a medicine used for several conditions [1].",
                                                       "[]"]))
    searched = []
    monkeypatch.setattr(chat, "retrieve", lambda kb, q, k=5: [])
    monkeypatch.setattr(chat, "web_search", lambda q: searched.append(q) or [])
    out = chat.run_chat("general", pid, code, cid, question)
    assert "suggest_specialist" not in out["flags"] and out["flags"]["route"] == "self_care"
    assert searched, "the General chat should search the web for these"


def test_one_cue_asks_screening_questions_then_cues_add_up(monkeypatch, patient):
    pid, code, cid = patient
    seen = []

    class Model:
        def __init__(self, replies):
            self.replies = list(replies)

        def invoke(self, msgs, config=None):
            seen.append(msgs[0].content)
            return type("R", (), {"content": self.replies.pop(0)})()

    model = Model([_triage("ra_possible", ["small_joint_pain"]), "Which joints, and for how long?", "[]",
                   _triage("ra", ["symmetric_joints"], summary="Both hands, 8 weeks."), "[]"])
    monkeypatch.setattr(chat, "get_chat_model", lambda temperature=None: model)
    _no_search(monkeypatch)

    first = chat.run_chat("general", pid, code, cid, "my finger joints hurt")
    assert first["answer"] == "Which joints, and for how long?"
    assert first["flags"]["route"] == "ra_possible" and first["flags"]["ra_cues"] == ["small_joint_pain"]
    assert "Do NOT diagnose RA" in seen[1]  # the answer prompt carried the screening instruction

    second = chat.run_chat("general", pid, code, cid, "both hands, for 8 weeks")
    assert "CUES ALREADY NOTED: small_joint_pain" in seen[3]  # the earlier cue was given back to triage
    assert second["flags"]["ra_cues"] == ["small_joint_pain", "symmetric_joints"]
    assert second["flags"]["suggest_specialist"] == "ra"


def test_see_doctor_route_adds_the_instruction_and_flag(monkeypatch, patient):
    pid, code, cid = patient
    monkeypatch.setattr(chat, "get_chat_model", _fake([_triage("see_doctor"), "Please book a visit soon.", "[]"]))
    monkeypatch.setattr(chat, "retrieve", lambda kb, q, k=5: [])
    monkeypatch.setattr(chat, "web_search", lambda q: [])
    out = chat.run_chat("general", pid, code, cid, "I've had a cough for five weeks and it's getting worse")
    assert out["flags"]["see_doctor"] is True and out["flags"]["route"] == "see_doctor"


def test_model_can_raise_an_emergency_the_phrases_missed(monkeypatch, patient):
    pid, code, cid = patient
    monkeypatch.setattr(chat, "get_chat_model", _fake([
        _triage("emergency", query="crushing chest pressure jaw pain"), "How long has the pressure lasted?", "[]"]))
    searched = []
    monkeypatch.setattr(chat, "retrieve", lambda kb, q, k=5: [])
    monkeypatch.setattr(chat, "web_search", lambda q: searched.append(q) or [])
    question = "there is an elephant sitting on my ribs and my jaw aches"
    assert not chat.screen_emergency(question).is_emergency
    out = chat.run_chat("general", pid, code, cid, question)
    assert out["flags"]["emergency"] is True and out["flags"]["categories"] == ["triage"]
    assert out["answer"].startswith(chat.emergency_message("en", ["triage"]))  # the warning comes first
    assert out["answer"].endswith("How long has the pressure lasted?")  # then the chat carries on
    assert searched == ["crushing chest pressure jaw pain"]


class _Recorder:
    """A fake model that records each system prompt and answers from a list."""

    def __init__(self, replies):
        self.replies, self.prompts = list(replies), []

    def invoke(self, msgs, config=None):
        self.prompts.append(msgs[0].content)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return type("R", (), {"content": reply})()


def test_an_emergency_phrase_warns_first_and_the_model_cannot_take_it_back(monkeypatch, patient):
    pid, code, cid = patient
    model = _Recorder([_triage("self_care"), "Is the pain spreading to your arm or jaw?", "[]"])
    monkeypatch.setattr(chat, "get_chat_model", lambda temperature=None: model)
    monkeypatch.setattr(chat, "retrieve", lambda kb, q, k=5: [])
    monkeypatch.setattr(chat, "web_search", lambda q: [])
    out = chat.run_chat("general", pid, code, cid, "عندي ألم في الصدر ومش قادر اتنفس")
    assert out["flags"]["emergency"] is True and out["flags"]["route"] == "emergency"
    assert "cardiac" in out["flags"]["categories"]
    assert out["answer"].index("123") < out["answer"].index("Is the pain spreading")
    assert "may be an emergency" in model.prompts[1]  # the follow-up was told an emergency is possible
    assert "suggest_specialist" not in out["flags"]


def test_self_harm_gets_a_supportive_follow_up_without_any_search(monkeypatch, patient):
    pid, code, cid = patient
    model = _Recorder([_triage("emergency"), "I'm here with you. Are you safe right now?", "[]"])
    monkeypatch.setattr(chat, "get_chat_model", lambda temperature=None: model)
    _no_search(monkeypatch)
    out = chat.run_chat("general", pid, code, cid, "I cut myself again and it's deeper than usual")
    assert "self_harm" in out["flags"]["categories"]
    assert out["answer"].endswith("Are you safe right now?")


def test_a_failed_follow_up_still_gives_the_warning(monkeypatch, patient):
    pid, code, cid = patient
    model = _Recorder([_triage("emergency"), RuntimeError("model down"), "[]"])
    monkeypatch.setattr(chat, "get_chat_model", lambda temperature=None: model)
    monkeypatch.setattr(chat, "retrieve", lambda kb, q, k=5: [])
    monkeypatch.setattr(chat, "web_search", lambda q: [])
    out = chat.run_chat("general", pid, code, cid, "I have crushing chest pain")
    assert out["answer"] == chat.emergency_message("en", ["cardiac"])


def test_a_message_the_filter_blocks_gets_the_warning_alone(monkeypatch, patient):
    pid, code, cid = patient

    class Blocked(Exception):
        code = "content_filter"

    model = _Recorder([Blocked("filtered due to the prompt triggering content management policy"), "[]"])
    monkeypatch.setattr(chat, "get_chat_model", lambda temperature=None: model)
    _no_search(monkeypatch)
    out = chat.run_chat("general", pid, code, cid, "something the filter blocks")
    assert out["answer"] == chat.emergency_message("en", ["triage"])
    assert len(model.prompts) == 2  # triage, then the memory step: no follow-up was attempted


def test_broken_triage_falls_back_to_fixed_phrases(monkeypatch, patient):
    pid, code, cid = patient
    monkeypatch.setattr(chat, "get_chat_model", _fake(["sorry, I cannot do that", "[]"]))
    _no_search(monkeypatch)
    out = chat.run_chat("general", pid, code, cid,
                        "I have morning stiffness and swollen knuckles on both hands for 2 months")
    # Mariam's rule: fixed phrases only say "screen first"; they never hand off to the RA chat on their own
    assert out["flags"]["route"] == "ra_possible" and "suggest_specialist" not in out["flags"]


def test_ra_chat_answers_ra_and_never_hands_off(monkeypatch):
    init_db()
    with session_scope() as db:
        p = register_patient(db, f"r{uuid.uuid4().hex[:10]}@x.test", "pw-123456", "R")
        conv = repo.create_conversation(db, p.id, ChatType.ra)
        pid, code, cid = p.id, p.patient_code, conv.id
    monkeypatch.setattr(chat, "get_chat_model", _fake([
        _triage("ra", query="methotrexate monitoring"), "Blood tests are checked regularly [1].", "[]"]))
    monkeypatch.setattr(chat, "retrieve", lambda kb, q, k=5: [Source(title="ACR guideline", snippet="..."),
                                                               Source(title="EULAR", snippet="...")])
    monkeypatch.setattr(chat, "web_search", lambda q: (_ for _ in ()).throw(AssertionError("KB was enough")))
    out = chat.run_chat("ra", pid, code, cid, "what tests do I need on methotrexate?")
    assert "Blood tests" in out["answer"] and len(out["sources"]) == 2
    assert "suggest_specialist" not in out["flags"]


def test_handoff_opens_an_ra_conversation_with_the_summary(patient):
    pid, _, _ = patient
    new_id = chat.open_specialist_conversation("ra", pid, "Stiff, swollen fingers on both hands for 2 months.", "en")
    with session_scope() as db:
        conv = db.get(chat.Conversation, new_id)
        assert conv.chat_type == ChatType.ra and conv.patient_id == pid
        first = repo.recent_messages(db, new_id, 5)[0]
        assert first.role == "assistant" and "Stiff, swollen fingers" in first.content
    arabic_id = chat.open_specialist_conversation("ra", pid, "", "ar")
    with session_scope() as db:
        assert "الروماتويد" in repo.recent_messages(db, arabic_id, 5)[0].content


def test_handoff_message_does_not_ask_again_what_the_patient_just_answered():
    """The handoff often follows the patient's answers to the screening questions; it must not repeat them."""
    for text in chat.HANDOFF_MESSAGES.values():
        assert "morning stiffness usually last" not in text and "تيبس الصباح" not in text
        assert not text.rstrip().endswith(("?", "؟"))


@pytest.mark.parametrize("language,expected", [("en", "Carried over from your General chat"),
                                               ("ar-eg", "منقول من المحادثة العامة"),
                                               ("ar", "منقول من المحادثة العامة")])
def test_ra_chat_opens_in_the_patients_language_even_if_the_summary_is_not(patient, language, expected):
    """The patient wrote in English but the model wrote the summary in Arabic (and the other way round): the RA chat
    still opens in the patient's language."""
    pid, _, _ = patient
    summary = ("ألم وتورم في مفاصل الأصابع في كلتا اليدين" if language == "en"
               else "Swollen finger joints on both hands")
    new_id = chat.open_specialist_conversation("ra", pid, summary, "en", language=language)
    with session_scope() as db:
        first = repo.recent_messages(db, new_id, 5)[0]
        assert expected in first.content and first.language == ("en" if language == "en" else "ar")


def test_documents_reach_only_the_ra_chat(patient):
    pid, _, cid = patient
    from medassist.db.models import Document, DocumentKind

    with session_scope() as db:
        db.add(Document(patient_id=pid, filename="cbc.pdf", content_type="application/pdf", storage_uri="x",
                        kind=DocumentKind.lab_report, extracted_text="RF 80 IU/mL high"))
        ra_id = repo.create_conversation(db, pid, ChatType.ra).id
    general = chat.load_context({"mode": "general", "patient_id": pid, "conversation_id": cid})
    ra = chat.load_context({"mode": "ra", "patient_id": pid, "conversation_id": ra_id})
    assert general["patient_docs"] == []
    assert any("cbc.pdf" in d for d in ra["patient_docs"])


def test_message_blocked_by_content_filter_is_treated_as_emergency(monkeypatch):
    from medassist.graphs import chat as chat_mod

    class Blocked(Exception):
        code = "content_filter"

    class Model:
        def invoke(self, *a, **k):
            raise Blocked("The response was filtered due to the prompt triggering Azure OpenAI's content management policy")

    monkeypatch.setattr(chat_mod, "get_chat_model", lambda **k: Model())
    out = chat_mod.triage({"question": "something the filter blocks", "language": "en", "history": [],
                           "prior_cues": []}, config={})
    assert out["route"] == "emergency" and out["route_decided_by"] == "content_filter"


def test_cues_alone_do_not_force_the_ra_chat(monkeypatch):
    from medassist.graphs import chat as chat_mod

    reply = ('{"route": "ra_possible", "ra_cues": ["small_joint_swelling", "symmetric_joints", "duration_6_weeks"],'
             ' "search_query": "swollen wrists", "summary": "Both wrists swollen for 2 months."}')

    class Model:
        def invoke(self, *a, **k):
            return type("R", (), {"content": reply})()

    monkeypatch.setattr(chat_mod, "get_chat_model", lambda **k: Model())
    out = chat_mod.triage({"question": "both my wrists are swollen for 2 months", "language": "en", "history": [],
                           "prior_cues": []}, config={})
    # Mariam's rule: the model decides; a count of cues never promotes "ra_possible" to "ra"
    assert out["route"] == "ra_possible" and out["route_decided_by"] == "model"


def test_term_meanings_go_to_flags_not_into_the_saved_answer(monkeypatch, patient):
    from medassist.glossary_markup import TERMS_MARKER

    pid, code, cid = patient
    raw = ("Dry eyes can come with Sjögren syndrome [1].\n" + TERMS_MARKER +
           ' [{"term": "Sjögren syndrome", "meaning": "An immune condition that dries the eyes and mouth."}]')
    seen = []
    model = FakeListChatModel(responses=[_triage("self_care", query="dry eyes"), raw, "[]"])
    real_invoke = model.invoke
    monkeypatch.setattr(chat, "get_chat_model", lambda temperature=None: model)
    monkeypatch.setattr(type(model), "invoke", lambda self, msgs, **k: seen.append(msgs) or real_invoke(msgs, **k))
    monkeypatch.setattr(chat, "retrieve", lambda kb, q, k=5: [Source(title="Dry eye", snippet="...")])
    monkeypatch.setattr(chat, "web_search", lambda q: [])

    out = chat.run_chat("general", pid, code, cid, "Why are my eyes dry?")
    assert out["answer"] == "Dry eyes can come with Sjögren syndrome [1]."
    assert out["flags"]["terms"][0]["term"] == "Sjögren syndrome"
    assert TERMS_MARKER in seen[1][0].content  # the answer prompt asks for the meanings
    with session_scope() as db:
        saved = repo.recent_messages(db, cid, 10)[-1]
        assert TERMS_MARKER not in saved.content and saved.flags["terms"]


def test_switch_off_leaves_the_term_request_out_of_the_prompt(monkeypatch, patient):
    from medassist.glossary_markup import TERMS_MARKER

    pid, code, cid = patient
    monkeypatch.setattr(chat.get_settings(), "term_explain_enabled", False)
    seen = []
    model = FakeListChatModel(responses=[_triage("self_care", query="dry eyes"), "Blink often.", "[]"])
    real_invoke = model.invoke
    monkeypatch.setattr(chat, "get_chat_model", lambda temperature=None: model)
    monkeypatch.setattr(type(model), "invoke", lambda self, msgs, **k: seen.append(msgs) or real_invoke(msgs, **k))
    monkeypatch.setattr(chat, "retrieve", lambda kb, q, k=5: [Source(title="Dry eye", snippet="...")])
    monkeypatch.setattr(chat, "web_search", lambda q: [])

    out = chat.run_chat("general", pid, code, cid, "Why are my eyes dry?")
    assert out["answer"] == "Blink often." and "terms" not in out["flags"]
    assert TERMS_MARKER not in seen[1][0].content


def test_user_message_keeps_what_the_patient_typed_and_attached(monkeypatch, patient):
    pid, code, cid = patient
    monkeypatch.setattr(chat, "get_chat_model", _fake([_triage("self_care", query="rash"), "It may be eczema.", "[]"]))
    monkeypatch.setattr(chat, "retrieve", lambda kb, q, k=5: [Source(title="Rash", snippet="...")])
    monkeypatch.setattr(chat, "web_search", lambda q: [])
    flags = {"display_text": "What is this rash?", "attachments": [{"name": "arm.png", "image": True}]}

    out = chat.run_chat("general", pid, code, cid,
                        "What is this rash?\n\n[Patient attached 1 image(s) for visual review: arm.png.]",
                        user_flags=flags)
    with session_scope() as db:
        saved = [m for m in repo.recent_messages(db, cid, 10) if m.role == "user"][-1]
        assert out["user_message_id"] == saved.id
        assert saved.flags == flags and "[Patient attached" in saved.content  # the model's history keeps the note


@pytest.mark.parametrize("mode", ["general", "ra"])
def test_small_talk_gets_a_short_reply_with_no_search_and_no_memory_call(monkeypatch, mode):
    init_db()
    with session_scope() as db:
        p = register_patient(db, f"s{uuid.uuid4().hex[:10]}@x.test", "pw-123456", "S")
        conv = repo.create_conversation(db, p.id, ChatType.general if mode == "general" else ChatType.ra)
        pid, code, cid = p.id, p.patient_code, conv.id
    seen = []
    model = FakeListChatModel(responses=[_triage("small_talk", query="hi"), "Hello! How can I help?"])
    real_invoke = model.invoke
    monkeypatch.setattr(chat, "get_chat_model", lambda temperature=None: model)
    monkeypatch.setattr(type(model), "invoke", lambda self, msgs, **k: seen.append(msgs) or real_invoke(msgs, **k))
    _no_search(monkeypatch)

    out = chat.run_chat(mode, pid, code, cid, "hi")
    assert out["answer"] == "Hello! How can I help?" and not out.get("sources")
    assert len(seen) == 2  # triage and the reply: no claim check, no memory update
    assert chat.SMALL_TALK_PROMPT in seen[1][0].content
    assert "ra_followup_required" not in out["flags"] and "suggest_specialist" not in out["flags"]
    with session_scope() as db:
        assert [m.role for m in repo.recent_messages(db, cid, 10)] == ["user", "assistant"]
        assert repo.recent_memories(db, pid, 10) == []


def test_an_emergency_phrase_wins_over_small_talk(monkeypatch, patient):
    pid, code, cid = patient
    monkeypatch.setattr(chat, "get_chat_model", _fake([_triage("small_talk"), "Are you safe right now?", "[]"]))
    monkeypatch.setattr(chat, "retrieve", lambda kb, q, k=5: [])
    monkeypatch.setattr(chat, "web_search", lambda q: [])
    out = chat.run_chat("general", pid, code, cid, "hi, I have crushing chest pain")
    assert out["flags"]["emergency"] is True
