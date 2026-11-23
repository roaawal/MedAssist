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


def test_the_short_version_swaps_only_the_instructions():
    from medassist.graphs.prompts import MODEL_B_PROMPT

    label = {"route": "self_care", "ra_cues": [], "search_query": "q", "summary": ""}
    full, short = model_b.to_example("a cold", [], label), model_b.to_example("a cold", [], label, short=True)
    assert short["messages"][0]["content"].startswith(MODEL_B_PROMPT)
    assert len(short["messages"][0]["content"]) < len(full["messages"][0]["content"]) / 5
    assert short["messages"][1:] == full["messages"][1:]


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


def test_the_test_set_file_and_reply_parsing():
    items = [{"id": "R1", "lang": "en", "route": "ra", "also_ok": ["ra_possible"], "text": "swollen knuckles",
              "history": [{"role": "user", "content": "my hands hurt"}, {"role": "assistant", "content": "Which?"}]}]
    ex = model_b.test_examples(items, short=True)[0]
    assert ex["id"] == "R1" and ex["also_ok"] == ["ra_possible"] and ex["messages"][-2]["content"] == "swollen knuckles"
    assert [m["role"] for m in ex["messages"]] == ["system", "user", "assistant", "user", "assistant"]
    assert model_b.model_b_route('sure {"route": "emergency", "ra_cues": []}') == "emergency"
    assert model_b.model_b_route('{"route": "maybe"}') == "" and model_b.model_b_route("no json") == ""


def test_full_ra_pattern_in_the_teachers_own_cues_becomes_ra():
    full = ["morning_stiffness_30min", "small_joint_swelling", "symmetric_joints"]
    part = ["morning_stiffness_30min", "small_joint_pain", "symmetric_joints"]  # no swelling: keep screening
    rows = [_routing_row("ra_symptoms:000", route="ra_possible", text="stiff swollen hands"),
            _routing_row("ra_symptoms:001", route="ra_possible", text="stiff hands"),
            _routing_row("own_results:000", route="ra_possible", text="RF positive, sore knuckles")]
    rows[0]["label"]["ra_cues"], rows[1]["label"]["ra_cues"] = full, part
    rows[2]["label"]["ra_cues"] = ["positive_rf_or_anti_ccp", "small_joint_pain"]
    train, dev, c = model_b.build(rows, [])
    learned = {e["messages"][-2]["content"]: json.loads(e["messages"][-1]["content"])["route"] for e in train + dev}
    assert learned == {"stiff swollen hands": "ra", "stiff hands": "ra_possible", "RF positive, sore knuckles": "ra"}
    assert c["relabelled"]["routing"] == 2
    emergency = {"route": "emergency", "ra_cues": full, "search_query": "q", "summary": ""}
    assert model_b.consistent_label(emergency) == (emergency, False)  # only ra_possible is ever changed


def test_patient_messages_can_be_repeated_in_train_only():
    rows = [_routing_row(f"minor:{i:03d}") for i in range(40)]
    train1, dev1, _ = model_b.build(rows, [])
    train3, dev3, c = model_b.build(rows, [], repeat_routing=3)
    assert len(train3) == 3 * len(train1) and len(dev3) == len(dev1) and c["train"] == len(train3)


def test_kb_labels_from_a_compatible_older_prompt_are_kept_but_routing_ones_are_not():
    old = next(iter(model_b.KB_COMPATIBLE_SHAS))
    kb = {**_kb_row(), "id": "k", "text": "How do I store Enbrel?", "prompt_sha": old,
          "label": {"route": "ra", "ra_cues": [], "search_query": "enbrel storage", "summary": ""}}
    stale = {**kb, "id": "k2", "prompt_sha": "something_else"}
    train, dev, c = model_b.build([_routing_row(sha="020264623944")], [kb, stale])
    assert [e["kind"] for e in train + dev] == ["kb"]
    assert c["left_out"]["routing: older prompt"] == 1 and c["left_out"]["knowledge base: older prompt"] == 1


def test_brand_names_get_their_generic_name_in_the_search_query():
    assert model_b.with_generic_names("Xeljanz common side effects") == "Xeljanz tofacitinib common side effects"
    assert model_b.with_generic_names("ACTEMRA-SC dose") == "ACTEMRA tocilizumab-SC dose"
    assert model_b.with_generic_names("Humira adalimumab in children") == "Humira adalimumab in children"
    assert model_b.with_generic_names("methotrexate dosing schedule") == "methotrexate dosing schedule"
    row = {**_routing_row(sha=next(iter(model_b.ROUTING_COMPATIBLE_SHAS))), "label": {
        "route": "ra", "ra_cues": [], "search_query": "storing Enbrel", "summary": "s"}}
    train, dev, c = model_b.build([row], [])
    assert json.loads((train + dev)[0]["messages"][-1]["content"])["search_query"] == "storing Enbrel etanercept"
    assert c["generic_added"]["routing"] == 1
