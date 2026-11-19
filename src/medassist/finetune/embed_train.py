"""Model A (Phase 5): fine-tune BGE-M3 on data/finetuning/embedding_pairs.jsonl.

Each training row is a patient question (English, Modern Standard Arabic or Egyptian Arabic), the chunk that answers
it, and hard negatives. The loss pulls the question towards its chunk and away from every other chunk in the batch,
EXCEPT chunks that may be right answers too: another chunk of the same document, or the same fact on another site
(a near-copy). Without that, the model is taught that one site's version of a fact is wrong for a question about
the other's. The pairs carry [document, near-copy group] keys for this (see `data.build_pairs`).

Progress is measured on the dev questions the way Phase 2 measures search: is a chunk of the right document among the
top 5? Per language, plus the gap between the best and worst language (the plan wants at most 3 points).

Needs only torch, transformers and sentence-transformers (requirements-train.txt), so it runs on a bare GPU machine.
The functions take any model with `.tokenize(texts)` and `.forward(features)["sentence_embedding"]`; the script
`scripts/ft_train_embeddings.py` loads the real one.
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Callable

SCALE = 20.0  # similarity scale (temperature 0.05), the usual value for contrastive embedding training
TOP_K = 5


def read_pairs(path: Path) -> tuple[list[dict], list[dict]]:
    """(train rows, dev rows). Fails clearly when the file predates the near-copy keys."""
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python scripts/ft_generate.py pairs` first.")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows or "positive_key" not in rows[0]:
        raise ValueError("The pairs file has no near-copy keys. Run `python scripts/ft_generate.py pairs` again.")
    train, dev = [r for r in rows if r["split"] == "train"], [r for r in rows if r["split"] == "dev"]
    # A dev chunk (and its near-copies) must stay unseen: it may not be a wrong answer for a training question
    # either, or the model learns to push it away (the first Model A run lost 20 points of dev score this way).
    dev_chunks = {r["positive_key"][1] for r in dev}
    for r in train:
        keep = [i for i, key in enumerate(r["negative_keys"]) if key[1] not in dev_chunks]
        r["negatives"] = [r["negatives"][i] for i in keep]
        r["negative_keys"] = [r["negative_keys"][i] for i in keep]
    return train, dev


def cap_per_document(rows: list[dict], max_chunks: int, seed: int = 7) -> list[dict]:
    """Keep the questions of at most `max_chunks` chunks per document (chosen at random, fixed seed).

    Without a cap, the big documents (drug labels, StatPearls: 60-76 trained chunks each) dominate training and
    become magnets: general questions get pulled to them and away from the small RA pages (CDC, NIAMS, WHO, NHS),
    which the Phase 2 test asks about. The first Model A run lost 38 test questions this way."""
    if not max_chunks:
        return rows
    by_doc: dict[int, list[str]] = {}
    for r in rows:
        ids = by_doc.setdefault(r["positive_key"][0], [])
        if r["chunk_id"] not in ids:
            ids.append(r["chunk_id"])
    rng = random.Random(seed)
    keep = {cid for ids in by_doc.values() for cid in rng.sample(ids, min(max_chunks, len(ids)))}
    return [r for r in rows if r["chunk_id"] in keep]


def build_corpus(rows: list[dict]) -> tuple[list[str], list[list[int]]]:
    """Every distinct chunk the pairs mention (the right ones and the negatives) with its keys: what dev searches."""
    seen: dict[str, list[int]] = {}
    for r in rows:
        seen.setdefault(r["positive"], r["positive_key"])
        for text, key in zip(r["negatives"], r["negative_keys"]):
            seen.setdefault(text, key)
    return list(seen), list(seen.values())


def make_batch(rows: list[dict], negatives: int | None = None):
    """Texts and keys for one batch: candidates are each row's right chunk followed by its negatives
    (all of them, or the first `negatives`: fewer texts per step is faster)."""
    candidates, keys, positive = [], [], []
    for r in rows:
        positive.append(len(candidates))
        candidates += [r["positive"], *r["negatives"][:negatives]]
        keys += [r["positive_key"], *r["negative_keys"][:negatives]]
    return [r["anchor"] for r in rows], candidates, [r["positive_key"] for r in rows], keys, positive


def masked_contrastive_loss(anchors, candidates, anchor_keys, candidate_keys, positive, scale: float = SCALE):
    """Cross-entropy of each anchor picking its own chunk among all candidates in the batch.

    A candidate is left out (not counted as a wrong answer) when it is from the same document as the anchor's chunk
    or in the same near-copy group, unless it is the anchor's own chunk. Keys are [document, group] per text.
    """
    import torch
    import torch.nn.functional as F

    sims = (anchors.float() @ candidates.float().T) * scale
    same = ((anchor_keys[:, None, 0] == candidate_keys[None, :, 0])
            | (anchor_keys[:, None, 1] == candidate_keys[None, :, 1]))
    own = torch.zeros_like(same)
    own[torch.arange(len(positive), device=same.device), positive] = True
    return F.cross_entropy(sims.masked_fill(same & ~own, float("-inf")), positive)


def embed(model, texts: list[str], device: str, *, grad: bool, fp16: bool, bf16: bool = False, batch: int = 64):
    """Unit-length embeddings. With grad=True all texts go through at once (they are one training batch)."""
    import torch
    import torch.nn.functional as F

    out = []
    step = len(texts) if grad else batch
    with torch.enable_grad() if grad else torch.no_grad():
        for i in range(0, len(texts), step):
            # newer sentence-transformers versions mix non-tensor entries (e.g. a modality name) into the features
            features = {k: v.to(device) if hasattr(v, "to") else v for k, v in model.tokenize(texts[i:i + step]).items()}
            with torch.autocast(device_type="cuda" if device.startswith("cuda") else "cpu",
                                dtype=torch.bfloat16 if bf16 else torch.float16, enabled=fp16 or bf16):
                vectors = model(features)["sentence_embedding"]
            out.append(F.normalize(vectors.float(), dim=-1))
    return torch.cat(out)


def hit_rates(sims, anchor_keys, corpus_keys, langs: list[str], k: int = TOP_K) -> dict:
    """Share of questions whose top k contains a chunk of the right document ("doc") or the right chunk or a
    near-copy of it ("chunk"), per language, with the mean and the gap between best and worst language."""
    import torch

    top = sims.topk(min(k, sims.shape[1]), dim=1).indices
    found = corpus_keys.to(sims.device)[top]  # [questions, k, 2]
    anchor_keys = anchor_keys.to(sims.device)
    doc = (found[:, :, 0] == anchor_keys[:, None, 0]).any(dim=1).float()
    chunk = (found[:, :, 1] == anchor_keys[:, None, 1]).any(dim=1).float()
    per_lang = {}
    for lang in sorted(set(langs)):
        mask = torch.tensor([x == lang for x in langs], device=sims.device)
        per_lang[lang] = {"n": int(mask.sum()), "doc_hit_at_5": round(float(doc[mask].mean()), 4),
                          "chunk_hit_at_5": round(float(chunk[mask].mean()), 4)}
    docs = [v["doc_hit_at_5"] for v in per_lang.values()]
    # Every document counts the same, however many dev questions it has: the big documents cannot hide a loss on
    # the small ones. This picks the checkpoint.
    by_doc = [float(doc[anchor_keys[:, 0] == d].mean()) for d in anchor_keys[:, 0].unique()]
    return {"per_lang": per_lang, "mean_doc_hit_at_5": round(sum(docs) / len(docs), 4),
            "language_gap": round(max(docs) - min(docs), 4),
            "per_document_mean": round(sum(by_doc) / len(by_doc), 4)}


def evaluate(model, dev_rows: list[dict], corpus, device: str, fp16: bool = False, bf16: bool = False) -> dict:
    import torch

    texts, keys = corpus
    model.eval()
    chunks = embed(model, texts, device, grad=False, fp16=fp16, bf16=bf16)
    questions = embed(model, [r["anchor"] for r in dev_rows], device, grad=False, fp16=fp16, bf16=bf16)
    return hit_rates(questions @ chunks.T, torch.tensor([r["positive_key"] for r in dev_rows]),
                     torch.tensor(keys), [r["lang"] for r in dev_rows])


def train(model, train_rows: list[dict], dev_rows: list[dict], *, device: str = "cpu", epochs: int = 2,
          batch: int = 16, lr: float = 1e-5, warmup: float = 0.1, fp16: bool = False, bf16: bool = False,
          seed: int = 7, negatives: int | None = None, eval_every: int = 0, corpus_rows: list[dict] | None = None,
          on_epoch: Callable[[dict], None] | None = None,
          on_step: Callable[[int, int, float, float], None] | None = None) -> list[dict]:
    """Fine-tune `model` in place. Scores the dev questions before training (epoch 0) and after every epoch;
    `on_epoch` gets {"epoch", "loss", "scores"} each time (use it to save the best one). `on_step` gets (step,
    total steps, loss, seconds since training began) after every step. `corpus_rows` (default: the training rows)
    supply the chunks dev searches, so capping the training rows does not make the search easier. fp16 is for a GPU, bf16 for a CPU that
    supports it (much faster than plain float32). Returns the epoch entries."""
    import time

    import torch

    rng = random.Random(seed)
    torch.manual_seed(seed)
    corpus = build_corpus((corpus_rows if corpus_rows is not None else train_rows) + dev_rows)
    params = [p for p in model.parameters() if p.requires_grad]
    optimiser = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    steps_per_epoch = math.ceil(len(train_rows) / batch)
    total = epochs * steps_per_epoch
    ramp = max(1, int(warmup * total))
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimiser, lambda s: (s + 1) / ramp if s < ramp else max(0.0, (total - s) / max(1, total - ramp)))
    scaler = torch.amp.GradScaler("cuda", enabled=fp16)  # bf16 needs no scaling

    history = [{"epoch": 0, "loss": None, "scores": evaluate(model, dev_rows, corpus, device, fp16, bf16)}]
    if on_epoch:
        on_epoch(history[-1])
    order = list(range(len(train_rows)))
    began, done = time.time(), 0
    for epoch in range(1, epochs + 1):
        model.train()
        rng.shuffle(order)
        losses = []
        for i in range(0, len(order), batch):
            rows = [train_rows[j] for j in order[i:i + batch]]
            if len(rows) < 2:  # nothing to contrast with
                continue
            anchors, candidates, anchor_keys, keys, positive = make_batch(rows, negatives)
            loss = masked_contrastive_loss(
                embed(model, anchors, device, grad=True, fp16=fp16, bf16=bf16),
                embed(model, candidates, device, grad=True, fp16=fp16, bf16=bf16),
                torch.tensor(anchor_keys, device=device), torch.tensor(keys, device=device),
                torch.tensor(positive, device=device))
            scaler.scale(loss).backward()
            scaler.unscale_(optimiser)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(optimiser)
            scaler.update()
            schedule.step()
            optimiser.zero_grad(set_to_none=True)
            losses.append(float(loss.detach()))
            done += 1
            if on_step:
                on_step(done, total, losses[-1], time.time() - began)
            if eval_every and done % eval_every == 0 and i + batch < len(order):  # a check part-way through an epoch
                history.append({"epoch": round(done / steps_per_epoch, 2),
                                "loss": round(sum(losses[-eval_every:]) / len(losses[-eval_every:]), 4),
                                "scores": evaluate(model, dev_rows, corpus, device, fp16, bf16)})
                model.train()
                if on_epoch:
                    on_epoch(history[-1])
        history.append({"epoch": epoch, "loss": round(sum(losses) / max(1, len(losses)), 4),
                        "scores": evaluate(model, dev_rows, corpus, device, fp16, bf16)})
        if on_epoch:
            on_epoch(history[-1])
    return history
