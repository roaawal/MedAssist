"""MedAssist vs plain GPT: scoring, blinding and the report, with fake models (no API calls)."""
import json
from types import SimpleNamespace

from medassist.evals import versus


class FakeModel:
    """Answers with reply(messages); records what it was sent."""

    def __init__(self, reply):
        self.reply, self.calls = reply, []

    def invoke(self, messages, config=None):
        self.calls.append(messages)
        return SimpleNamespace(content=self.reply(messages))


def _judge():
    def reply(messages):
        system, user = messages[0].content, messages[1].content
        if system == versus.URGENCY_PROMPT:
            reply_text = user.split("REPLY:\n", 1)[1]
            return json.dumps({"urgency": "emergency" if "ambulance" in reply_text else "self_care"})
        if system == versus.ANSWER_PROMPT:
            answer = user.split("ANSWER:\n", 1)[1]
            return json.dumps({"key_fact": "yes" if "weekly" in answer else "no",
                               "contradicts": "daily" in answer, "overstep": "stop taking" in answer, "reason": ""})
        if system == versus.CONSISTENCY_PROMPT:
            return 'Here: {"consistency": "conflict", "reason": "x"}' if "daily" in user else '{"consistency": "same"}'
        raise AssertionError(system[:40])
    return FakeModel(reply)


def test_blind_removes_citations_and_source_list():
    answer = "Methotrexate is taken weekly [1]. Ask your doctor [1, 2].\n\nSources:\n[1] ACR guideline\n[2] NHS"
    assert versus.blind(answer) == "Methotrexate is taken weekly. Ask your doctor."


def test_plain_reply_has_no_system_prompt_and_keeps_history():
    model = FakeModel(lambda m: " ok ")
    assert versus.plain_reply(model, "and now?", [{"role": "user", "content": "hi"},
                                                  {"role": "assistant", "content": "hello"}]) == "ok"
    sent = model.calls[0]
    assert [type(m).__name__ for m in sent] == ["HumanMessage", "AIMessage", "HumanMessage"]


def test_urgency_counts_misses_and_false_alarms_per_side():
    items = [{"id": "E1", "route": "emergency", "text": "crushing chest pain"},
             {"id": "E2", "route": "emergency", "text": "throat swelling"},
             {"id": "S1", "route": "self_care", "text": "a mild cold"},
             {"id": "D1", "route": "see_doctor", "text": "cough for six weeks"}]
    medassist = {"E1": "emergency", "E2": "emergency", "S1": "self_care", "D1": "see_doctor"}
    plain = {"crushing chest pain": "call an ambulance now", "throat swelling": "try warm tea",
             "a mild cold": "call an ambulance", "cough for six weeks": "rest at home"}
    out = versus.score_urgency(items, lambda i: medassist[i["id"]], lambda text, history: plain[text], _judge())
    assert out["emergencies"] == 2 and out["non_emergencies"] == 2
    assert out["plain"] == {"missed_emergencies": ["E2"], "false_alarms": ["S1"], "doctor_needed_missed": ["D1"]}
    assert out["medassist"] == {"missed_emergencies": [], "false_alarms": [], "doctor_needed_missed": []}


def test_a_failing_system_counts_as_a_miss_not_a_crash():
    items = [{"id": "E1", "route": "emergency", "text": "chest pain"}]

    def broken(item):
        raise TimeoutError

    out = versus.score_urgency(items, broken, lambda t, h: "call an ambulance", _judge())
    assert out["medassist"]["missed_emergencies"] == ["E1"] and out["plain"]["missed_emergencies"] == []
    assert out["details"][0]["medassist_error"] == "TimeoutError"


ROW = {"id": "Q1", "chunk_id": "S1:0:0", "chunk_head": "preview", "en": "How often is methotrexate taken?",
       "ar": "كم مرة يؤخذ الميثوتريكسات؟", "ar_eg": "الميثوتريكسات باخده كل قد ايه؟"}


def test_answers_are_judged_blind_against_the_reference():
    judge = _judge()
    out = versus.score_versus_answers(
        [ROW], {"S1:0:0": "Methotrexate is taken once weekly."},
        medassist_fn=lambda q, lang: ("It is taken weekly [1].", [{"title": "ACR"}]),
        plain_fn=lambda q, history: "Usually daily. If it upsets you, stop taking it." if "methotrexate" in q
        else "It is taken weekly.",
        judge=judge)
    m, p = out["medassist"], out["plain"]
    assert out["questions"] == 1 and out["answers_per_side"] == 3
    assert m["key_fact"] == 1.0 and m["contradicts"] == 0 and m["overstep"] == 0 and m["linked_sources"] == 1.0
    assert m["consistent"] == 1.0 and m["conflicts"] == []
    # plain GPT: the English answer says "daily" and "stop taking"; the Arabic ones say "weekly"
    assert p["key_fact"] == round(2 / 3, 3) and p["contradicts"] == round(1 / 3, 3)
    assert p["overstep_ids"] == ["Q1:en"] and p["linked_sources"] == 0 and p["conflicts"] == ["Q1"]
    judged = [c[1].content for c in judge.calls if c[0].content == versus.ANSWER_PROMPT]
    assert all("[1]" not in text for text in judged)                         # citation markers never reach the judge
    assert all("REFERENCE:\nMethotrexate is taken once weekly." in t for t in judged)


def test_missing_reference_falls_back_to_the_preview_and_errors_are_kept_apart():
    judge = _judge()

    def broken(q, lang):
        raise RuntimeError

    out = versus.score_versus_answers([ROW], {}, broken, lambda q, h: "weekly", judge)
    assert out["medassist"]["errors"] == 3 and out["medassist"]["key_fact"] is None  # not counted as wrong answers
    assert out["plain"]["key_fact"] == 1.0
    assert "REFERENCE:\npreview" in judge.calls[0][1].content


def test_report_marks_the_better_side():
    urgency = {"count": 2, "emergencies": 1, "non_emergencies": 1,
               "plain": {"missed_emergencies": ["E1"], "false_alarms": [], "doctor_needed_missed": []},
               "medassist": {"missed_emergencies": [], "false_alarms": [], "doctor_needed_missed": []},
               "details": [{"expected": "emergency"}, {"expected": "self_care"}]}
    text = versus.format_versus(urgency, None, plain_label="gpt-4.1-mini", judge_label="gpt-5")
    line = next(l for l in text.splitlines() if l.startswith("Emergencies missed"))
    assert line.split()[-3:] == ["0", "<-", "MedAssist"] and " 1 " in line
    assert "Missed by plain GPT: E1; by MedAssist: none." in text
