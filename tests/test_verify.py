"""Phase 4: claim-versus-source check, its eval score, and Langfuse redaction."""
import json
import uuid

from langchain_core.language_models.fake_chat_models import FakeListChatModel

from medassist import observability, verify
from medassist.auth import register_patient
from medassist.config import get_settings
from medassist.db import repository as repo
from medassist.db.models import ChatType
from medassist.db.session import init_db, session_scope
from medassist.evals.scoring import format_report, score_answers
from medassist.graphs import chat
from medassist.rag.retriever import Source

SOURCES = [Source(title="ACR guideline", snippet="Methotrexate is the first-line DMARD for RA."),
           Source(title="Drug label", snippet="Take folic acid to reduce side effects of methotrexate.")]


def _model(results):
    return FakeListChatModel(responses=[json.dumps({"results": results})])


def test_split_claims_finds_cited_sentences_in_both_languages():
    answer = ("Methotrexate is usually the first medicine [1]. It is taken weekly, not daily [1, 2].\n"
              "- **Folic acid** helps with side effects [2][1]\n"
              "Ask your rheumatologist about it.\n"
              "الميثوتريكسات هو العلاج الأول عادةً [1]. هل لديك أسئلة؟")
    claims = verify.split_claims(answer)
    assert [c.cites for c in claims] == [[1], [1, 2], [1, 2], [1], [1]]
    assert claims[2].text == "Folic acid helps with side effects"
    assert claims[3].text == "Ask your rheumatologist about it." and claims[3].inherited
    assert claims[4].text.startswith("الميثوتريكسات")
    assert verify.split_claims("No citations here.") == []


def test_check_claims_counts_verdicts_and_never_counts_skipped_claims_as_supported():
    answer = "Methotrexate is first-line [1]. Take folic acid [2]. Take it with grapefruit [2]. Biologics cure RA [7]."
    model = _model([{"id": 1, "verdict": "supported", "reason": "stated"},
                    {"id": 2, "verdict": "partial", "reason": "no dose"}])  # claim 3 skipped by the checker
    out = verify.check_claims(answer, SOURCES, model)
    assert (out["total"], out["supported"], out["partial"], out["unsupported"]) == (4, 1, 1, 2)
    assert out["rate"] == 0.25
    reasons = {c["text"]: c["reason"] for c in out["claims"]}
    assert reasons["Biologics cure RA."] == "cites a source that was not provided"
    assert reasons["Take it with grapefruit."] == "not checked"


def test_check_claims_sends_only_the_cited_sources_to_the_checker():
    seen = []

    class Model:
        def invoke(self, msgs, config=None):
            seen.append(msgs[1].content)
            return type("R", (), {"content": json.dumps({"results": [{"id": 1, "verdict": "supported"}]})})()

    verify.check_claims("Folic acid helps [2].", SOURCES, Model())
    assert "Drug label" in seen[0] and "ACR guideline" not in seen[0]


def test_answer_without_citations_is_not_checked():
    class Boom:
        def invoke(self, *a, **k):
            raise AssertionError("no model call expected")

    out = verify.check_claims("Rest and drink fluids.", SOURCES, Boom())
    assert out["total"] == 0 and out["rate"] is None


def _patient():
    init_db()
    with session_scope() as db:
        p = register_patient(db, f"v{uuid.uuid4().hex[:10]}@x.test", "pw-123456", "V")
        conv = repo.create_conversation(db, p.id, ChatType.ra)
        return p.id, p.patient_code, conv.id


def test_ra_answer_is_checked_and_the_result_saved_with_the_message(monkeypatch):
    monkeypatch.setattr(get_settings(), "claim_check_enabled", True)
    pid, code, cid = _patient()
    triage = json.dumps({"route": "ra", "ra_cues": [], "search_query": "methotrexate", "summary": ""})
    check = json.dumps({"results": [{"id": 1, "verdict": "supported"}, {"id": 2, "verdict": "unsupported",
                                                                       "reason": "not in source"}]})
    model = FakeListChatModel(responses=[triage, "It is first-line [1]. It cures RA [2].", check, "[]"])
    monkeypatch.setattr(chat, "get_chat_model", lambda temperature=None: model)
    monkeypatch.setattr(chat, "retrieve", lambda kb, q, k=5: list(SOURCES))
    out = chat.run_chat("ra", pid, code, cid, "how does my methotrexate work?")
    check = out["flags"]["claim_check"]
    assert (check["total"], check["supported"], check["unsupported"]) == (2, 1, 1)
    with session_scope() as db:
        saved = repo.recent_messages(db, cid, 5)[-1]
        assert saved.flags["claim_check"]["supported"] == 1


def test_failed_check_never_fails_the_answer(monkeypatch):
    monkeypatch.setattr(get_settings(), "claim_check_enabled", True)

    class Broken:
        def invoke(self, *a, **k):
            raise TimeoutError

    monkeypatch.setattr(chat, "get_chat_model", lambda temperature=None: Broken())
    state = {"answer": "It is first-line [1].", "sources": [s.to_dict() for s in SOURCES], "flags": {"route": "ra"}}
    out = chat.verify_node(state, config={})
    assert out["flags"] == {"route": "ra", "claim_check": {"error": "TimeoutError"}}


def test_check_is_skipped_when_off_or_without_sources(monkeypatch):
    monkeypatch.setattr(get_settings(), "claim_check_enabled", False)
    assert chat.verify_node({"answer": "x [1].", "sources": [SOURCES[0].to_dict()]}, config={}) == {}
    monkeypatch.setattr(get_settings(), "claim_check_enabled", True)
    assert chat.verify_node({"answer": "x [1].", "sources": []}, config={}) == {}


def test_eval_scores_claims_by_language_and_reports_against_the_target():
    rows = [{"id": "Q1", "en": "q", "ar": "س", "ar_eg": "س"}]

    def check(answer, sources):
        return verify.check_claims(answer, SOURCES, _model([{"id": 1, "verdict": "supported"},
                                                             {"id": 2, "verdict": "partial", "reason": "no dose"}]))

    out = score_answers(rows, lambda q, lang: ("First-line [1]. Folic acid daily [2].", SOURCES), check)
    assert out["claims"] == 6 and out["supported"] == 3 and out["rate"] == 0.5
    assert out["rate_by_language"] == {"en": 0.5, "ar": 0.5, "ar_eg": 0.5}
    report = format_report(None, None, out)
    assert "ANSWERS (claim check)" in report and "FAIL  Cited claims supported by their source: 50%" in report


def test_eval_reports_latency_split_by_term_meanings():
    rows = [{"id": "Q1", "en": "q", "ar": "س", "ar_eg": "س"}]
    timings = {"en": {"answer_ms": 3000, "generation_ms": 2000, "terms": 2},
               "ar": {"answer_ms": 5000, "generation_ms": 4000, "terms": 0},
               "ar_eg": {"answer_ms": 4000, "generation_ms": 3000, "terms": 1}}
    check = lambda answer, sources: {"total": 0, "supported": 0, "partial": 0, "unsupported": 0, "claims": []}  # noqa: E731
    out = score_answers(rows, lambda q, lang: ("x", [], timings[lang]), check)
    lat = out["latency"]
    assert lat["answer_ms"]["mean"] == 4000 and lat["answer_ms"]["max"] == 5000
    assert lat["generation_ms_with_terms"]["mean"] == 2500 and lat["generation_ms_without_terms"]["n"] == 1
    assert lat["terms_per_answer"] == 1.0 and lat["check_ms"]["n"] == 3
    assert "triage + search + writer: 4.0" in format_report(None, None, out)


def test_langfuse_mask_removes_text_but_keeps_structure():
    data = {"messages": [{"role": "user", "content": "my CRP is 18"}], "tokens": 42, "ok": True, "empty": ""}
    assert observability.redact(data=data) == {
        "messages": [{"role": "[redacted]", "content": "[redacted]"}], "tokens": 42, "ok": True, "empty": ""}


def test_tracing_off_adds_no_callbacks_and_scores_are_a_no_op():
    cfg = observability.run_config(session_id="s", user_id="PT-1", tags=["t"], run_name="r")
    assert "callbacks" not in cfg and "langfuse_trace_id" not in cfg["metadata"]
    observability.score_trace(cfg, "claims_supported", 1.0)  # no error


def test_a_sources_line_is_not_counted_as_a_claim():
    answer = "Rituximab raises infection risk [1].\n\nالمصادر: [1], [2]\nSources: [1][2]\n**References:** [2]"
    assert [c.text for c in verify.split_claims(answer)] == ["Rituximab raises infection risk."]


def test_answer_prompt_tells_the_writer_how_citations_are_checked():
    from medassist.safety import SAFETY_SYSTEM_PROMPT

    assert "checked automatically" in SAFETY_SYSTEM_PROMPT and "WITHOUT a citation" in SAFETY_SYSTEM_PROMPT


def test_advice_sentence_loses_its_citation_and_is_not_counted():
    answer = ("Methotrexate is first-line [1]. Please discuss your dose with your rheumatologist [1].\n"
              "ناقش ذلك مع طبيبك [2].")
    model = _model([{"id": 1, "verdict": "supported"}, {"id": 2, "verdict": "advice"}, {"id": 3, "verdict": "advice"}])
    out = verify.check_claims(answer, SOURCES, model)
    assert (out["total"], out["supported"], out["advice"], out["rate"]) == (1, 1, 2, 1.0)
    assert out["answer"] == ("Methotrexate is first-line [1]. Please discuss your dose with your rheumatologist.\n"
                             "ناقش ذلك مع طبيبك.")
    assert [c["text"] for c in out["claims"]] == ["Methotrexate is first-line."]


def test_verify_node_puts_the_cleaned_answer_in_the_state(monkeypatch):
    monkeypatch.setattr(get_settings(), "claim_check_enabled", True)
    monkeypatch.setattr(chat, "get_chat_model", lambda temperature=None: _model(
        [{"id": 1, "verdict": "supported"}, {"id": 2, "verdict": "advice"}]))
    state = {"answer": "It is first-line [1]. Ask your doctor [1].", "sources": [s.to_dict() for s in SOURCES],
             "flags": {}}
    out = chat.verify_node(state, config={})
    assert out["answer"] == "It is first-line [1]. Ask your doctor."
    assert "answer" not in out["flags"]["claim_check"] and out["flags"]["claim_check"]["advice"] == 1


def test_paragraph_cited_once_at_the_end_is_checked_sentence_by_sentence():
    answer = ("The usual dose is 5 mg twice daily. The XR form is 11 mg once daily. Ask your doctor about it [1].\n"
              "Do you take other medicines? It can interact with them [2].\n"
              "Rest helps.")
    claims = verify.split_claims(answer)
    assert [(c.text, c.cites, c.inherited) for c in claims] == [
        ("The usual dose is 5 mg twice daily.", [1], True), ("The XR form is 11 mg once daily.", [1], True),
        ("Ask your doctor about it.", [1], False), ("It can interact with them.", [2], False)]


def test_citation_on_closing_advice_moves_to_the_facts_it_covered():
    answer = "The usual dose is 5 mg twice daily. The XR form is 11 mg once daily. Ask your doctor about it [1]."
    model = _model([{"id": 1, "verdict": "supported"}, {"id": 2, "verdict": "partial", "reason": "x"},
                    {"id": 3, "verdict": "advice"}])
    out = verify.check_claims(answer, SOURCES, model)
    assert (out["total"], out["supported"], out["partial"], out["advice"]) == (2, 1, 1, 1)
    assert out["answer"] == "The usual dose is 5 mg twice daily. The XR form is 11 mg once daily [1]. Ask your doctor about it."


def test_a_list_cited_once_after_it_is_checked_item_by_item():
    answer = ("Common treatments include:\n1. DMARDs slow the disease.\n2. Steroids calm flares.\n"
              "Work with your rheumatologist [1].\n\nRest helps.")
    claims = verify.split_claims(answer)
    assert [c.text for c in claims if c.inherited] == ["DMARDs slow the disease.", "Steroids calm flares."]


class _Scripted:
    """Replies in order; records what it was asked."""
    def __init__(self, *replies):
        self.replies, self.asked = list(replies), []

    def invoke(self, msgs, config=None):
        self.asked.append(msgs[0].content[:40])
        return type("R", (), {"content": self.replies.pop(0)})()


def _verdicts(*v):
    return json.dumps({"results": [{"id": i, "verdict": x, "reason": "r"} for i, x in enumerate(v, 1)]})


def test_doubtful_sentences_are_corrected_once_and_checked_again():
    answer = "Methotrexate is usually the first medicine used for RA [1]. NIH backs it [1]."
    fixed = "Methotrexate is usually the first medicine used for RA [1]."
    model = _Scripted(_verdicts("supported", "unsupported"), fixed, _verdicts("supported"))
    out = verify.check_and_revise(answer, SOURCES, model)
    assert out["revised"] and out["answer"] == fixed and (out["total"], out["supported"]) == (1, 1)
    assert model.asked[1].startswith("You correct a medical answer")


def test_correction_is_dropped_when_it_is_not_better_or_guts_the_answer():
    answer = "Methotrexate is first-line [1]. It is the best drug for everyone with RA, always [1]."
    worse = _Scripted(_verdicts("supported", "partial"), answer.replace("always", "usually"),
                      _verdicts("partial", "partial"))
    out = verify.check_and_revise(answer, SOURCES, worse)
    assert not out["revised"] and out["answer"] == answer
    gutted = _Scripted(_verdicts("supported", "partial"), "OK [1].")
    assert not verify.check_and_revise(answer, SOURCES, gutted)["revised"]


def test_no_correction_when_everything_is_supported_or_correction_is_off():
    answer = "Methotrexate is first-line [1]. Folic acid helps [2]."
    model = _Scripted(_verdicts("supported", "supported"))
    assert not verify.check_and_revise(answer, SOURCES, model)["revised"] and len(model.asked) == 1
    model = _Scripted(_verdicts("supported", "unsupported"))
    assert not verify.check_and_revise(answer, SOURCES, model, revise_once=False)["revised"]


def test_abbreviations_do_not_end_a_sentence():
    answer = "It does not prevent relapse of P. vivax malaria [1]. Use e.g. folic acid with it [2]."
    assert [c.text for c in verify.split_claims(answer)] == [
        "It does not prevent relapse of P. vivax malaria.", "Use e.g. folic acid with it."]


def test_cited_numbers_reads_every_citation_style():
    assert verify.cited_numbers("A [1]. B [2, 3]. C [4][5]. D [6، 7].") == {1, 2, 3, 4, 5, 6, 7}
    assert verify.cited_numbers("Hello! How can I help?") == set()


def test_sources_box_lists_only_cited_sources_with_their_numbers():
    from medassist.ui import cited_sources

    sources = [{"title": f"S{i}"} for i in range(1, 6)]
    assert [n for n, _ in cited_sources(sources, "Rest helps [1]. Fluids too [3].")] == [1, 3]
    assert cited_sources(sources, "Hello! How can I help?") == []  # a greeting: no Sources box
    assert cited_sources(sources, "Out of range [9].") == []
    assert len(cited_sources(sources, None)) == 5
