"""Labels written in a Claude chat: export the batches, then put the answers into the label files."""
import json

from medassist.finetune import chat_labels, routing


def _row(i, text="a cold", history=None, sha="old", group="minor"):
    return {"id": f"{group}:{i:03d}:en", "item_id": f"{group}:{i:03d}", "group": group, "lang": "en",
            "routes": ["self_care"], "history": history or [], "text": text, "agree": True, "over_warn": False,
            "label": {"route": "self_care", "ra_cues": [], "search_query": "common cold", "summary": ""},
            "label_source": "model", "prompt_sha": sha}


def test_batches_hold_only_what_the_labeller_needs(tmp_path):
    rows = [_row(i) for i in range(5)] + [_row(9, history=[{"role": "user", "content": "hi"}])]
    paths = chat_labels.export_batches(rows, tmp_path, "routing", size=4)
    assert [p.name for p in paths] == ["routing_001.jsonl", "routing_002.jsonl"]
    first = [json.loads(l) for l in paths[0].read_text(encoding="utf-8").splitlines()]
    assert set(first[0]) == {"id", "text"}
    last = [json.loads(l) for l in paths[1].read_text(encoding="utf-8").splitlines()]
    assert last[-1]["history"] == [{"role": "user", "content": "hi"}]


def test_answers_replace_the_label_and_count_as_current():
    rows = [_row(0, group="made_up"), _row(1, group="made_up"), _row(2, text="crushing chest pain", group="made_up")]
    answers = [{"id": rows[0]["id"], "route": "see_doctor", "ra_cues": ["not_a_cue"], "search_query": "q",
                "summary": ""},
               {"id": rows[1]["id"], "route": "maybe"},  # unusable: row left as it was
               {"id": rows[2]["id"], "route": "emergency", "ra_cues": [], "search_query": "chest pain", "summary": ""},
               {"id": "nope", "route": "self_care", "search_query": "q"}]
    out, c = chat_labels.apply_answers(rows, answers, "routing")
    assert c == {"applied": 2, "unusable": 1, "unknown_id": 1}
    assert out[0]["label"] == {"route": "see_doctor", "ra_cues": [], "search_query": "q", "summary": ""}
    assert out[0]["prompt_sha"] == routing.prompt_sha() and out[0]["label_source"] == "claude_chat"
    assert out[0]["agree"] is False  # see_doctor is not a route this situation allows: kept out of training (made_up allows only self_care)
    assert out[1] == rows[1]
    assert out[2]["agree"] is True and out[2]["over_warn"] is True
    assert [r["id"] for r in chat_labels.todo(out)] == [rows[1]["id"]]


def test_kb_rows_keep_their_written_search_query():
    kb = {"id": "k1", "lang": "en", "split": "train", "text": "How do I store Enbrel?", "label_source": "model",
          "prompt_sha": "old", "label": {"route": "ra", "ra_cues": [], "search_query": "storing etanercept",
                                         "summary": ""}}
    out, _ = chat_labels.apply_answers([kb], [{"id": "k1", "route": "self_care", "search_query": "enbrel"}], "kb")
    assert out[0]["label"]["route"] == "self_care" and out[0]["label"]["search_query"] == "storing etanercept"
