"""Model B's training file: same input as the app's triage step, the JSON answer, and safe row selection."""
import json

from langchain_core.language_models.fake_chat_models import FakeListChatModel

from medassist.finetune import model_b, routing


def _kb_row(q="How do I store Enbrel?", split="train", lang="en"):
    return {"question": q, "lang": lang, "search_query": "storing etanercept (Enbrel) injection",
            "chunk_id": "S023:4:0", "source_code": "S023", "reuse_policy": "ingest", "split": split}


def test_a_kb_question_gets_the_triage_route_but_keeps_its_ideal_search_query():
    reply = json.dumps({"route": "ra", "ra_cues": [], "search_query": "enbrel storage", "summary": "x"})
    row = model_b.label_kb_row(FakeListChatModel(responses=[reply]), _kb_row())
    assert row["label"]["route"] == "ra" and row["label"]["search_query"] == "storing etanercept (Enbrel) injection"
    assert row["prompt_sha"] == routing.prompt_sha() and row["split"] == "train"


def test_kb_labelling_resumes(tmp_path):
    reply = json.dumps({"route": "self_care", "ra_cues": [], "search_query": "q", "summary": ""})
    rows = [_kb_row("a"), _kb_row("b")]
    path = tmp_path / "kb.jsonl"
    assert model_b.run_kb_labels(FakeListChatModel(responses=[reply, "broken"]), rows, path) == 1
    assert model_b.run_kb_labels(FakeListChatModel(responses=[reply]), rows, path) == 1


def test_an_example_is_the_app_triage_input_then_the_json_answer():
    label = {"route": "ra", "ra_cues": ["small_joint_pain"], "search_query": "methotrexate side effects",
             "summary": "s"}
    history = [{"role": "user", "content": "I take methotrexate"}, {"role": "assistant", "content": "OK"}]
    ex = model_b.to_example("and the side effects?", history, label)
    roles = [m["role"] for m in ex["messages"]]
    assert roles == ["system", "user", "assistant", "user", "assistant"]
    assert "triage step" in ex["messages"][0]["content"] and ex["messages"][3]["content"] == "and the side effects?"
    assert json.loads(ex["messages"][-1]["content"]) == label


def _routing_row(item_id="minor:000", agree=True, route="self_care", text="a cold", sha=None):
    return {"id": f"{item_id}:en", "item_id": item_id, "group": item_id.split(":")[0], "lang": "en",
            "routes": ["self_care"], "history": [], "text": text, "agree": agree,
            "label": {"route": route, "ra_cues": [], "search_query": "common cold", "summary": ""},
            "prompt_sha": sha or routing.prompt_sha()}


def test_build_uses_only_safe_current_rows():
    kb = {**_kb_row(split="dev"), "id": "k", "text": "How do I store Enbrel?", "prompt_sha": routing.prompt_sha(),
          "label": {"route": "ra", "ra_cues": [], "search_query": "enbrel storage", "summary": ""}}
    rows = [_routing_row(),
            _routing_row("persistent:007", agree=False),
            _routing_row("minor:001", sha="old"),
            _routing_row("minor:002", text="I have crushing chest pain", route="self_care")]
    blocked = {**kb, "id": "k2", "label_source": "content_filter", "label": {**kb["label"], "route": "emergency"}}
    train, dev, c = model_b.build(rows, [kb, blocked])
    assert c["left_out"]["knowledge base: blocked by Azure's content filter"] == 1
    assert c["train"] + c["dev"] == 2  # one routing row + the knowledge-base row
    assert any(e["kind"] == "kb" for e in dev)  # knowledge-base rows keep their split
    assert c["left_out"]["routing: fixed emergency phrase, not labelled emergency"] == 1
    assert c["left_out"]["routing: disagrees with its situation"] == 1 and c["left_out"]["routing: older prompt"] == 1


def test_all_languages_of_a_routing_message_land_in_the_same_split():
    assert len({model_b.is_dev_message("cardiac:004") for _ in range(3)}) == 1
    share = sum(model_b.is_dev_message(f"g:{i:03d}") for i in range(1000)) / 1000
    assert 0.05 < share < 0.15
