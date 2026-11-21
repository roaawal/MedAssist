"""Phase 5, Model A training logic, on a toy encoder (no GPU, no BGE-M3). Skipped when torch is not installed."""
import json
import zlib

import pytest

torch = pytest.importorskip("torch")

from medassist.finetune import embed_train as et  # noqa: E402


def _t(rows):
    return torch.tensor(rows)


def test_a_near_copy_or_same_document_chunk_is_not_a_wrong_answer():
    e = torch.eye(4)
    # Two questions about the same fact; row 1's right chunk is the same fact from another site (same group 7).
    anchors = e[[0, 0]]
    candidates = e[[0, 2, 0, 3]]  # row 0: right chunk, one negative; row 1: right chunk (copy), one negative
    anchor_keys = _t([[1, 7], [2, 7]])
    candidate_keys = _t([[1, 7], [5, 5], [2, 7], [6, 6]])
    positive = _t([0, 2])

    masked = et.masked_contrastive_loss(anchors, candidates, anchor_keys, candidate_keys, positive)
    unmasked = et.masked_contrastive_loss(anchors, candidates, _t([[1, 1], [2, 2]]), _t([[1, 1], [5, 5], [2, 2], [6, 6]]),
                                          positive)
    assert float(unmasked) > float(masked) + 0.3  # without the keys the copy counts against the model
    expected = torch.nn.functional.cross_entropy(_t([[20.0, 0.0, 0.0], [20.0, 0.0, 0.0]]), _t([0, 0]))
    assert float(masked) == pytest.approx(float(expected), abs=1e-5)  # only the real negatives remain


def test_same_document_siblings_are_left_out_too():
    e = torch.eye(3)
    loss = et.masked_contrastive_loss(e[[0]], e[[0, 0, 2]], _t([[1, 1]]), _t([[1, 1], [1, 9], [4, 4]]), _t([0]))
    assert float(loss) == pytest.approx(float(torch.nn.functional.cross_entropy(_t([[20.0, 0.0]]), _t([0]))), abs=1e-5)


def test_hit_rates_count_the_right_document_per_language():
    sims = _t([[0.9, 0.1, 0.0], [0.0, 0.2, 0.8], [0.7, 0.6, 0.1]])
    corpus_keys = _t([[10, 10], [11, 11], [12, 12]])
    anchor_keys = _t([[10, 10], [10, 10], [11, 11]])  # question 1 misses at k=1; question 2 is found at k=2
    one = et.hit_rates(sims, anchor_keys, corpus_keys, ["en", "ar", "ar"], k=1)
    assert one["per_lang"]["en"]["doc_hit_at_5"] == 1.0 and one["per_lang"]["ar"]["doc_hit_at_5"] == 0.0
    two = et.hit_rates(sims, anchor_keys, corpus_keys, ["en", "ar", "ar"], k=2)
    assert two["per_lang"]["ar"]["doc_hit_at_5"] == 0.5 and two["language_gap"] == 0.5
    assert two["per_document_mean"] == 0.75  # document 10: 1 of 2 found, document 11: 1 of 1


def test_big_documents_are_capped_and_a_chunk_keeps_all_its_questions():
    rows = [{"chunk_id": f"big{c}", "positive_key": [1, c], "lang": lang} for c in range(10) for lang in ("en", "ar")]
    rows += [{"chunk_id": "small0", "positive_key": [2, 99], "lang": "en"}]
    capped = et.cap_per_document(rows, 3)
    big = {r["chunk_id"] for r in capped if r["positive_key"][0] == 1}
    assert len(big) == 3 and len(capped) == 3 * 2 + 1  # both languages of a kept chunk stay; the small one is kept
    assert capped == et.cap_per_document(rows, 3) and et.cap_per_document(rows, 0) == rows


def test_pairs_file_without_keys_is_refused_with_the_fix(tmp_path):
    path = tmp_path / "p.jsonl"
    path.write_text(json.dumps({"anchor": "q", "positive": "c", "negatives": [], "split": "train"}) + "\n")
    with pytest.raises(ValueError, match="pairs"):
        et.read_pairs(path)
    with pytest.raises(FileNotFoundError):
        et.read_pairs(tmp_path / "missing.jsonl")


def test_a_dev_chunk_is_never_a_wrong_answer_in_training(tmp_path):
    def row(split, group, negatives, doc=0):
        return {"anchor": "q", "positive": f"c{group}", "split": split, "lang": "en", "positive_key": [doc, group],
                "negatives": [f"c{g}" for g in negatives], "negative_keys": [[5, g] for g in negatives]}

    path = tmp_path / "p.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in [row("train", 1, [2, 9, 3]), row("dev", 9, [1], doc=5)]) + "\n")
    train, dev = et.read_pairs(path)
    # chunk 9 is dev and goes; chunks 2 and 3 share its document (5) but stay as wrong answers
    assert train[0]["negatives"] == ["c2", "c3"] and train[0]["negative_keys"] == [[5, 2], [5, 3]]
    assert dev[0]["negatives"] == ["c1"]  # dev rows are left as they are


class ToyEncoder(torch.nn.Module):
    """Bag-of-words stand-in with the same interface as a SentenceTransformer."""

    def __init__(self):
        super().__init__()
        self.table = torch.nn.Embedding(512, 16)

    def tokenize(self, texts):
        ids = [[zlib.crc32(w.encode()) % 512 for w in t.split()] or [0] for t in texts]
        width = max(map(len, ids))
        return {"ids": _t([row + [-1] * (width - len(row)) for row in ids])}

    def forward(self, features):
        ids = features["ids"]
        mask = (ids >= 0).unsqueeze(-1).float()
        vectors = (self.table(ids.clamp(min=0)) * mask).sum(1) / mask.sum(1).clamp(min=1)
        return {"sentence_embedding": vectors}


def _toy_rows():
    topics = range(10)
    chunk = {t: " ".join(f"w{t}_{k}" for k in range(8)) for t in topics}

    def row(t, n, split):
        others = [u for u in topics if u != t][n % 3:][:3]
        return {"anchor": f"what is w{t}_{n % 8} w{t}_{(n + 3) % 8}", "positive": chunk[t], "lang": "en", "split": split,
                "negatives": [chunk[u] for u in others], "positive_key": [t, t], "negative_keys": [[u, u] for u in others]}

    return [row(t, n, "train") for t in topics for n in range(6)], [row(t, n + 20, "dev") for t in topics for n in range(2)]


def test_scores_can_also_be_taken_part_way_through_an_epoch():
    train_rows, dev_rows = _toy_rows()  # 60 rows, batch 8 -> 8 steps per epoch
    history = et.train(ToyEncoder(), train_rows, dev_rows, epochs=2, batch=8, lr=0.05, eval_every=5, seed=3)
    assert [h["epoch"] for h in history] == [0, 0.62, 1, 1.25, 1.88, 2]


def test_training_learns_and_reports_every_epoch():
    train_rows, dev_rows = _toy_rows()
    seen = []
    model = ToyEncoder()
    history = et.train(model, train_rows, dev_rows, epochs=4, batch=8, lr=0.05, on_epoch=seen.append, seed=3)
    assert [h["epoch"] for h in history] == [0, 1, 2, 3, 4] and seen == history
    assert history[0]["loss"] is None and history[1]["loss"] > history[4]["loss"]
    assert history[4]["scores"]["mean_doc_hit_at_5"] >= history[0]["scores"]["mean_doc_hit_at_5"]
    assert history[4]["scores"]["mean_doc_hit_at_5"] >= 0.9
