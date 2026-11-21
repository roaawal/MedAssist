"""Train Model A: fine-tune BGE-M3 for RA search (Phase 5). Run on a GPU machine (an Azure NC4as_T4_v3 VM or a Colab T4).

    pip install -r requirements-train.txt
    python scripts/ft_train_embeddings.py --eval-only      # score the untouched BGE-M3 on the dev questions first
    python scripts/ft_train_embeddings.py                  # train; the best epoch is saved to models/bge-m3-ra
    python scripts/ft_train_embeddings.py --limit 64 --epochs 1   # a quick check that everything runs

Needs data/finetuning/embedding_pairs.jsonl (made by `scripts/ft_generate.py pairs`; copy it to the GPU machine, it
is not in git). Prints, per epoch, the training loss and "right document in the top 5" on the dev questions per
language. The frozen word-embedding table and gradient checkpointing keep a 568M-parameter model inside 16 GB.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medassist.finetune import PAIRS_FILE  # noqa: E402
from medassist.finetune.embed_train import build_corpus, cap_per_document, evaluate, read_pairs, train  # noqa: E402

OUT_DIR = Path(__file__).resolve().parents[1] / "models" / "bge-m3-ra"


def show(entry: dict) -> None:
    s = entry["scores"]
    langs = "  ".join(f"{lang} {v['doc_hit_at_5']:.1%}" for lang, v in s["per_lang"].items())
    loss = "" if entry["loss"] is None else f"loss {entry['loss']:.3f}   "
    print(f"epoch {entry['epoch']}   {loss}right document in top 5: {langs}   "
          f"mean {s['mean_doc_hit_at_5']:.1%}   gap {s['language_gap'] * 100:.1f} points   "
          f"per-document mean {s['per_document_mean']:.1%}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default=str(PAIRS_FILE))
    ap.add_argument("--model", default="BAAI/bge-m3")
    ap.add_argument("--out", default=str(OUT_DIR))
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=16, help="questions per step (each brings 1 chunk and 3 negatives)")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--max-len", type=int, default=512, help="tokens per chunk; chunks are about 300")
    ap.add_argument("--limit", type=int, help="use only this many training pairs (a quick check)")
    ap.add_argument("--eval-only", action="store_true", help="score the model as it is and stop")
    ap.add_argument("--allow-cpu", action="store_true",
                    help="run without a GPU: slow, but it works (see the README for how to estimate the time)")
    ap.add_argument("--bf16", action="store_true", help="CPU only: use bfloat16, usually much faster than float32")
    ap.add_argument("--train-layers", type=int, default=0,
                    help="train only the top N of the 24 layers (0 = all): faster and lighter, a little less gain")
    ap.add_argument("--eval-every", type=int, default=0,
                    help="also score the dev questions every N steps, to see early whether training helps")
    ap.add_argument("--negatives", type=int, help="hard negatives per question, 1-3 (default all 3): fewer is faster")
    ap.add_argument("--max-chunks-per-doc", type=int, default=0,
                    help="train on at most N chunks per document (0 = all), so big documents do not dominate")
    args = ap.parse_args()

    import torch
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu" and not args.allow_cpu:
        sys.exit("No GPU found. Run this on a GPU machine, or add --allow-cpu to run (slowly) on the CPU.")
    train_rows, dev_rows = read_pairs(Path(args.pairs))
    all_train_rows = train_rows  # every chunk stays in the dev search, capped or not
    train_rows = cap_per_document(train_rows, args.max_chunks_per_doc)
    if args.limit:
        train_rows = all_train_rows = train_rows[:args.limit]
        dev_rows = dev_rows[:max(8, args.limit // 4)]
    print(f"{len(train_rows)} training pairs, {len(dev_rows)} dev pairs, device {device}")

    model = SentenceTransformer(args.model, device=device)
    model.max_seq_length = args.max_len
    if args.eval_only:
        show({"epoch": 0, "loss": None,
              "scores": evaluate(model, dev_rows, build_corpus(all_train_rows + dev_rows), device,
                                 fp16=device == "cuda", bf16=args.bf16 and device == "cpu")})
        return

    encoder = model[0].auto_model
    encoder.embeddings.word_embeddings.weight.requires_grad_(False)  # 256M of the 568M parameters: not worth moving
    if args.train_layers:  # freeze the bottom layers: no gradients for them, so each step is cheaper
        for param in encoder.embeddings.parameters():
            param.requires_grad_(False)
        for layer in encoder.encoder.layer[:-args.train_layers]:
            for param in layer.parameters():
                param.requires_grad_(False)
    encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    out, best = Path(args.out), {"score": -1.0}

    def on_epoch(entry: dict) -> None:
        show(entry)
        score = entry["scores"]["per_document_mean"]  # every document counts the same (see hit_rates)
        if not entry["epoch"]:  # epoch 0 is the untouched model: the score to beat, never saved
            best["score"] = score
        elif score > best["score"]:  # a model worse than the untouched one is never saved
            best["score"] = score
            model.save(str(out))
            (out / "training_log.json").write_text(json.dumps(history_so_far + [entry], indent=2), encoding="utf-8")
            print(f"  saved to {out}", flush=True)
        elif entry["epoch"]:
            print("  not better than the best so far: not saved", flush=True)
        history_so_far.append(entry)

    def on_step(step: int, total: int, loss: float, seconds: float) -> None:
        if step <= 3 or step % 10 == 0:
            per = seconds / step
            print(f"  step {step}/{total}   loss {loss:.3f}   {per:.1f} s/step   "
                  f"about {per * (total - step) / 3600:.1f} h left", flush=True)

    history_so_far: list[dict] = []
    train(model, train_rows, dev_rows, device=device, epochs=args.epochs, batch=args.batch, lr=args.lr,
          negatives=args.negatives, eval_every=args.eval_every, corpus_rows=all_train_rows,
          fp16=device == "cuda", bf16=args.bf16 and device == "cpu", on_epoch=on_epoch, on_step=on_step)
    print(f"Best epoch saved to {out}. Next: compare it with text-embedding-3-large on the Phase 2 test set.")


if __name__ == "__main__":
    main()
