"""Phase 5: training-data generation (no model or network calls)."""
import json

from langchain_core.language_models.fake_chat_models import FakeListChatModel

from medassist.evals.questions import Chunk
from medassist.finetune import data

TEXT = "Methotrexate is usually the first medicine for RA. " * 8  # long enough to be usable


def _chunk(cid, url, text=TEXT, policy="ingest"):
    return Chunk(cid, text, "S1", url, "T", "", policy)


def _reply(n=3, usable=True):
    qs = [{"en": f"q{i}", "ar": f"س{i}", "ar_eg": f"س{i} ايه", "search_query": f"query {i}"} for i in range(n)]
    return json.dumps({"usable": usable, "questions": qs})


def test_questions_are_parsed_and_capped_at_three():
    row = data.generate_questions(FakeListChatModel(responses=[_reply(5)]), _chunk("c1", "u1"))
    assert len(row["questions"]) == 3 and row["reuse_policy"] == "ingest"
    assert data.generate_questions(FakeListChatModel(responses=[_reply(usable=False)]), _chunk("c1", "u1")) is None
    broken = json.dumps({"usable": True, "questions": [{"en": "only english"}]})
    assert data.generate_questions(FakeListChatModel(responses=[broken]), _chunk("c1", "u1")) is None


def test_training_chunks_leave_out_test_chunks_short_ones_and_disallowed_sources():
    chunks = [_chunk("a", "u1"), _chunk("b", "u1"), _chunk("c", "u2", text="short"),
              _chunk("d", "u3", policy="ingest_after_review")]
    assert [c.chunk_id for c in data.training_chunks(chunks, held_out={"b"})] == ["a", "d"]
    assert [c.chunk_id for c in data.training_chunks(chunks, set(), {"ingest"})] == ["a", "b"]


def test_question_run_resumes_and_remembers_unusable_chunks(tmp_path):
    path = tmp_path / "q.jsonl"
    chunks = [_chunk("a", "u1"), _chunk("b", "u2"), _chunk("c", "u3")]

    class Flaky:
        def __init__(self):
            self.calls = 0

        def invoke(self, msgs):
            self.calls += 1
            if self.calls == 2:
                raise TimeoutError  # chunk b fails: must be retried next run
            return type("R", (), {"content": _reply(usable=self.calls != 3)})()

    assert data.run_questions(Flaky(), chunks, path) == 3
    assert data.done_chunk_ids(path) == {"a", "c"}  # c was unusable: recorded, not retried
    second = FakeListChatModel(responses=[_reply(2)])
    assert data.run_questions(second, chunks, path) == 2
    assert data.done_chunk_ids(path) == {"a", "b", "c"}


def test_dev_holds_out_about_a_tenth_of_chunks_stably():
    ids = [f"chunk{i}" for i in range(2000)]
    dev = [c for c in ids if data.is_dev_chunk(c)]
    assert 150 <= len(dev) <= 250 and dev == [c for c in ids if data.is_dev_chunk(c)]


def test_a_dev_chunk_takes_its_near_copy_but_not_its_document():
    dev_id = next(f"d{i}" for i in range(100) if data.is_dev_chunk(f"d{i}"))
    train_ids = [f"t{i}" for i in range(100) if not data.is_dev_chunk(f"t{i}")][:2]
    chunks = {dev_id: _chunk(dev_id, "u1", "dose"), train_ids[0]: _chunk(train_ids[0], "u2", "dose copy"),
              train_ids[1]: _chunk(train_ids[1], "u1", "storage")}
    vectors = {"dose": [1, 0], "dose copy": [0.99, 0.01], "storage": [0, 1]}
    q = lambda en: {"en": en, "ar": en + " ar", "ar_eg": en + " eg", "search_query": "s"}  # noqa: E731
    rows = [{"chunk_id": c, "questions": [q(f"question about {c}")]} for c in chunks]
    distinct = iter([[1, 0]] * 3 + [[0, 1]] * 3 + [[-1, 0]] * 3)  # one direction per question: none dropped
    pairs, _, _ = data.build_pairs(rows, chunks, lambda texts: [vectors.get(t) or next(distinct) for t in texts])
    split = {p["chunk_id"]: p["split"] for p in pairs}
    assert split == {dev_id: "dev", train_ids[0]: "dev", train_ids[1]: "train"}  # same document stays in training


def test_hard_negatives_come_from_other_documents_and_skip_near_copies():
    chunks = {
        "pos": _chunk("pos", "u1", "methotrexate weekly dose"),
        "same_doc": _chunk("same_doc", "u1", "methotrexate folic acid"),
        "copy": _chunk("copy", "u2", "methotrexate weekly dose copy"),
        "neg1": _chunk("neg1", "u3", "methotrexate liver tests"),
        "neg2": _chunk("neg2", "u4", "exercise and joints"),
    }
    vectors = {"methotrexate weekly dose": [1, 0, 0], "methotrexate folic acid": [0.9, 0.1, 0],
               "methotrexate weekly dose copy": [0.99, 0.01, 0], "methotrexate liver tests": [0.7, 0.7, 0],
               "exercise and joints": [0, 0, 1]}
    rows = [{"chunk_id": "pos", "questions": [{"en": "how often methotrexate", "ar": "a", "ar_eg": "b",
                                               "search_query": "methotrexate dosing frequency"}]}]

    def embed(texts):
        return [vectors.get(t, [1, 0.05, 0]) for t in texts]

    pairs, queries, dropped = data.build_pairs(rows, chunks, embed, negatives=2)
    assert dropped == 0
    assert len(pairs) == 3 and {p["lang"] for p in pairs} == {"en", "ar", "ar_eg"}
    en = next(p for p in pairs if p["lang"] == "en")
    assert en["positive"] == "methotrexate weekly dose"
    assert en["negatives"] == ["methotrexate liver tests", "exercise and joints"]  # not same doc, not the copy
    # keys are [document, near-copy group]: the positive and its near-copy (other site) share a group, others do not
    assert len(en["negative_keys"]) == 2 and en["positive_key"][1] != en["negative_keys"][0][1]
    assert data.near_copy_groups(data._normalise([vectors[c.text] for c in chunks.values()]))[0] ==         data.near_copy_groups(data._normalise([vectors[c.text] for c in chunks.values()]))[2]  # pos and copy: one group
    assert queries[0]["search_query"] == "methotrexate dosing frequency" and queries[0]["split"] == "train"


def test_same_question_about_two_chunks_is_kept_once():
    chunks = {"a": _chunk("a", "u1", "cloudy solution a"), "b": _chunk("b", "u1", "cloudy solution b"),
              "c": _chunk("c", "u2", "storage")}
    q = lambda en: {"en": en, "ar": en + " ar", "ar_eg": en + " eg", "search_query": "s"}  # noqa: E731
    rows = [{"chunk_id": "a", "questions": [q("is cloudy enbrel ok"), q("how to store it")]},
            {"chunk_id": "b", "questions": [q("is cloudy enbrel ok?")]}]
    vectors = {"is cloudy enbrel ok": [1, 0, 0], "is cloudy enbrel ok?": [0.99, 0.02, 0], "how to store it": [0, 1, 0]}

    def embed(texts):
        return [vectors.get(t.replace(" ar", "").replace(" eg", ""), [0, 0, 1]) for t in texts]

    pairs, _, dropped = data.build_pairs(rows, chunks, embed)
    assert dropped == 1 and len(pairs) == 6
    assert {p["chunk_id"] for p in pairs if p["anchor"].startswith("is cloudy")} == {"a"}


def test_styles_are_three_different_ones_spread_evenly():
    from collections import Counter

    picks = [data.styles_for(f"S{i}:{j}:0") for i in range(40) for j in range(50)]
    assert all(len(set(p)) == 3 for p in picks) and data.styles_for("a:1:0") == data.styles_for("a:1:0")
    counts = Counter(s for p in picks for s in p)
    assert set(counts) == set(data.STYLES) and max(counts.values()) < 1.15 * min(counts.values())
    row = data.generate_questions(FakeListChatModel(responses=[_reply(3)]), _chunk("c1", "u1"))
    assert [q["style"] for q in row["questions"]] == data.styles_for("c1")
