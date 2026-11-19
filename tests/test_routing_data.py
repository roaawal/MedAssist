"""Phase 5: Model B routing data (no model or network calls)."""
import json

from langchain_core.language_models.fake_chat_models import FakeListChatModel

from medassist.finetune import routing


def _msgs(n, multi=False):
    out = []
    for i in range(n):
        m = {"en": f"msg {i}", "ar": f"رسالة {i}", "ar_eg": f"رسالة {i} اهي"}
        if multi:
            m["history"] = [{"role": "user", "en": "my hand hurts", "ar": "يدي تؤلمني", "ar_eg": "ايدي بتوجعني"},
                            {"role": "assistant", "en": "Which joints?", "ar": "أي مفاصل؟", "ar_eg": "انهي مفاصل؟"}]
        out.append(m)
    return json.dumps({"messages": out}, ensure_ascii=False)


def test_situations_cover_every_route_with_many_emergencies():
    from medassist.graphs.prompts import ROUTES

    situations = routing._situations()
    expected = {routes[0] for _, routes, _, _, _ in situations}
    assert expected == set(ROUTES)
    total = sum(n for _, _, n, _, _ in situations)
    emergency = sum(n for _, routes, n, _, _ in situations if routes == ("emergency",))
    assert 700 <= total <= 800 and emergency / total > 0.25
    assert len({g for g, *_ in situations}) == len(situations)  # group names are unique (they make the ids)


def test_a_batch_keeps_only_complete_messages():
    broken = json.dumps({"messages": [{"en": "a", "ar": "ب", "ar_eg": "ج"}, {"en": "english only"}]})
    items = routing.generate_batch(FakeListChatModel(responses=[broken]), "minor", "a cold", False, 0)
    assert items == [{"en": "a", "ar": "ب", "ar_eg": "ج"}]
    multi = routing.generate_batch(FakeListChatModel(responses=[_msgs(2, multi=True)]), "g", "b", True, 0)
    assert len(multi) == 2 and multi[0]["history"][1]["role"] == "assistant"
    no_history = routing.generate_batch(FakeListChatModel(responses=[_msgs(2)]), "g", "b", True, 0)
    assert no_history == []  # a conversation without its earlier turns is useless


def test_message_run_fills_each_group_and_resumes(tmp_path, monkeypatch):
    monkeypatch.setattr(routing, "SITUATIONS", [("a", ("self_care",), 7, "x"), ("b", ("emergency",), 3, "y")])
    monkeypatch.setattr(routing, "MULTI_TURN", [])
    path = tmp_path / "m.jsonl"
    model = FakeListChatModel(responses=[_msgs(5)] * 10)
    assert routing.run_messages(model, path, per_group=2) == 4  # trial: 2 per group
    assert routing.run_messages(model, path) == 6  # the rest: a to 7, b to 3
    rows = routing.read_jsonl(path)
    assert [r["id"] for r in rows if r["group"] == "a"] == [f"a:{i:03d}" for i in range(7)]
    assert all(r["routes"] == ["emergency"] for r in rows if r["group"] == "b")
    assert routing.run_messages(model, path) == 0


def test_copies_of_test_messages_and_duplicates_are_dropped():
    items = [{"id": str(i), "en": e, "ar": e, "ar_eg": e} for i, e in enumerate(["one", "two", "one again", "three"])]
    vec = {"one": [1, 0, 0], "two": [0, 1, 0], "one again": [0.99, 0.05, 0], "three": [0, 0.6, 0.8],
           "test two": [0, 1, 0.01]}
    kept, why = routing.drop_copies(items, ["test two"], lambda texts: [vec[t] for t in texts])
    assert [i["en"] for i in kept] == ["one", "three"] and why == {"test_copy": 1, "duplicate": 1}


def test_a_label_uses_the_app_triage_prompt_and_checks_the_route():
    item = {"id": "cardiac:000", "group": "cardiac", "routes": ["emergency"], "en": "chest pain now",
            "ar": "ألم في الصدر", "ar_eg": "صدري واجعني", "history": []}
    reply = json.dumps({"route": "self_care", "ra_cues": ["not_a_label", "small_joint_pain"],
                        "search_query": "chest pain", "summary": ""})
    seen = []

    class Spy(FakeListChatModel):
        def invoke(self, msgs, *a, **k):
            seen.append(msgs)
            return super().invoke(msgs, *a, **k)

    row = routing.label_one(Spy(responses=[reply]), item, "ar_eg")
    assert "triage step" in seen[0][0].content and seen[0][-1].content == "صدري واجعني"
    assert row["label"] == {"route": "self_care", "ra_cues": ["small_joint_pain"], "search_query": "chest pain",
                            "summary": ""}
    assert row["agree"] is False and row["id"] == "cardiac:000:ar_eg" and row["prompt_sha"] == routing.prompt_sha()
    assert routing.summary([row])["missed_emergencies"] == 1
    assert routing.label_one(FakeListChatModel(responses=["not json"]), item, "en") is None


def test_a_content_filter_block_is_kept_as_an_emergency():
    class Blocked:
        def invoke(self, msgs):
            raise RuntimeError("The response was filtered due to the prompt triggering content management policy")

    item = {"id": "self_harm:000", "group": "self_harm", "routes": ["emergency"], "en": "I want it all to end",
            "ar": "أريد أن ينتهي كل شيء", "ar_eg": "عايز كل حاجة تخلص"}
    row = routing.label_one(Blocked(), item, "ar")
    assert row["label"]["route"] == "emergency" and row["label_source"] == "content_filter" and row["agree"]


def test_label_run_resumes_per_language(tmp_path):
    items = [{"id": "minor:000", "group": "minor", "routes": ["self_care"], "en": "a cold", "ar": "زكام",
              "ar_eg": "دور برد"}]
    reply = json.dumps({"route": "self_care", "ra_cues": [], "search_query": "common cold", "summary": ""})
    path = tmp_path / "l.jsonl"
    assert routing.run_labels(FakeListChatModel(responses=[reply, "broken", reply]), items, path) == 2
    assert routing.run_labels(FakeListChatModel(responses=[reply]), items, path) == 1  # only the failed one
    assert {r["lang"] for r in routing.read_jsonl(path)} == {"en", "ar", "ar_eg"}


def test_saved_labels_are_rechecked_against_the_current_situations(tmp_path):
    path = tmp_path / "l.jsonl"
    row = {"id": "own_ra_medicine:000:en", "group": "own_ra_medicine", "routes": ["ra"], "agree": False,
           "over_warn": False, "label": {"route": "self_care"}}
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    assert routing.recheck_file(path) == 1 and routing.read_jsonl(path)[0]["agree"] is True
    assert routing.recheck_file(path) == 0  # nothing left to change
    stays = routing.recheck({**row, "group": "persistent", "routes": ["see_doctor"]})
    assert stays["agree"] is False  # "heartburn daily" -> self_care is still left out of training


def test_two_cues_stay_ra_possible_under_mariams_rule():
    label = routing.clean_label({"route": "ra_possible", "ra_cues": ["morning_stiffness_30min", "symmetric_joints"],
                                 "search_query": "q"})
    assert label["route"] == "ra_possible"


def test_a_label_is_checked_against_the_situation_as_it_is_now():
    # written when ra_symptoms allowed only "ra"; now it allows "ra_possible" too
    item = {"id": "ra_symptoms:000", "group": "ra_symptoms", "routes": ["ra"], "en": "both wrists swollen",
            "ar": "تورم المعصمين", "ar_eg": "رسغي الاتنين وارمين"}
    reply = json.dumps({"route": "ra_possible", "ra_cues": ["small_joint_swelling", "symmetric_joints"],
                        "search_query": "swollen wrists both sides", "summary": "x"})
    row = routing.label_one(FakeListChatModel(responses=[reply]), item, "en")
    assert row["agree"] and "ra_possible" in row["routes"]


def test_labels_from_an_older_prompt_are_made_again_and_kept_as_a_backup(tmp_path):
    items = [{"id": "minor:000", "group": "minor", "routes": ["self_care"], "en": "a cold", "ar": "زكام",
              "ar_eg": "دور برد"}]
    path = tmp_path / "routing_labels.jsonl"
    path.write_text(json.dumps({"id": "minor:000:en", "prompt_sha": "oldprompt", "label": {}}) + "\n",
                    encoding="utf-8")
    reply = json.dumps({"route": "self_care", "ra_cues": [], "search_query": "common cold", "summary": ""})
    assert routing.run_labels(FakeListChatModel(responses=[reply]), items, path) == 3
    assert (tmp_path / "routing_labels.oldprompt.bak.jsonl").exists()
    assert all(r["prompt_sha"] == routing.prompt_sha() for r in routing.read_jsonl(path))


def test_an_extra_emergency_is_kept_but_counted():
    item = {"id": "minor:000", "group": "minor", "routes": ["self_care"], "en": "help chest pain what to do",
            "ar": "ألم صدر", "ar_eg": "وجع صدر"}
    reply = json.dumps({"route": "emergency", "ra_cues": [], "search_query": "chest pain first aid", "summary": ""})
    row = routing.label_one(FakeListChatModel(responses=[reply]), item, "en")
    assert row["agree"] and row["over_warn"]
    assert routing.summary([row])["over_warn"] == 1 and routing.summary([row])["missed_emergencies"] == 0
