"""Everyday / Egyptian Arabic health words → English medical terms for search and answers."""
import pytest

from medassist import colloquial
from medassist.graphs import chat


def en(text):
    return colloquial.english_terms(text)


@pytest.mark.parametrize("text, expected", [
    ("عندي خشونة في الركبة من سنة", "osteoarthritis"),
    ("الخشونة بتزيد في الشتا؟", "osteoarthritis"),                       # article prefix
    ("رجلي وارمة من امبارح", "swelling"),                               # ورم = swelling, not tumour
    ("عندي مية على الركبه", "knee effusion (fluid on the knee)"),       # ة written as ه
    ("هو الميثوتركسات بيأثر على الكبد؟", "methotrexate"),
    ("نتيجة سرعة الترسيب عالية", "erythrocyte sedimentation rate (ESR)"),
    ("وعندي تيبس الصبح ساعة", "morning stiffness"),
    ("عندي غضروف في ضهري", "herniated (slipped) disc"),
    ("بالروماتويد ولا لأ؟", "rheumatoid arthritis"),                    # بال prefix
    ("ركبتي فيها خشونة", "osteoarthritis"),
])
def test_recognises_colloquial_terms(text, expected):
    assert expected in en(text)


def test_tolerates_diacritics_and_hamza_forms():
    assert "anaemia" in en("عندي أنيميا")                      # أ vs ا
    assert "osteoarthritis" in en("خُشُونَة")                   # harakat


def test_rheumatoid_and_osteoarthritis_are_not_confused():
    assert en("عندي خشونة") == ["osteoarthritis"]
    assert "osteoarthritis" not in en("عندي روماتويد")
    assert "rheumatic fever" in en("كان عندي حمى روماتيزمية وانا صغير")


def test_no_false_hits_on_unrelated_text():
    assert en("ازيك يا دكتور، عايز اسأل سؤال") == []
    assert en("What is methotrexate?") == []


def test_hint_block_carries_the_warning_note():
    block = colloquial.hint_block("رجلي فيها ورم")
    assert "swelling" in block and "NOT a tumour" in block


def _state(question, language="ar-eg"):
    return {"question": question, "language": language, "history": []}


def test_triage_prompt_gets_hints_and_answer_sees_them(monkeypatch):
    seen = {}

    class Model:
        def invoke(self, msgs, config=None):
            seen["system"] = msgs[0].content
            return type("R", (), {"content": '{"route": "self_care", "ra_cues": [], '
                                             '"search_query": "knee osteoarthritis treatment", "summary": ""}'})()

    monkeypatch.setattr(chat, "get_chat_model", lambda temperature=None: Model())
    out = chat.triage(_state("الخشونة في ركبتي بتتعالج إزاي؟"), config={})
    assert out["search_query"] == "knee osteoarthritis treatment" and out["route"] == "self_care"
    assert "osteoarthritis" in seen["system"] and "NOT rheumatoid arthritis" in seen["system"]
    assert "osteoarthritis" in out["term_hints"]


def test_triage_failure_still_searches_with_english_terms(monkeypatch):
    class Broken:
        def invoke(self, *a, **k):
            raise RuntimeError("model down")

    monkeypatch.setattr(chat, "get_chat_model", lambda temperature=None: Broken())
    out = chat.triage(_state("الخشونة بتتعالج إزاي؟"), config={})
    assert "osteoarthritis" in out["search_query"]
    assert out["route"] == "self_care"  # no model and no RA phrases: treated as a small illness


def test_triage_ignores_unknown_routes_and_cue_labels(monkeypatch):
    class Model:
        def invoke(self, msgs, config=None):
            return type("R", (), {"content": '{"route": "diagnose_ra", "ra_cues": ["small_joint_pain", "made_up"], '
                                             '"search_query": "x"}'})()

    monkeypatch.setattr(chat, "get_chat_model", lambda temperature=None: Model())
    out = chat.triage(_state("my finger joints hurt", "en"), config={})
    assert out["route"] == "self_care" and out["ra_cues"] == ["small_joint_pain"]
