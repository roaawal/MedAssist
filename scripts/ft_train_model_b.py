"""Train Model B: Qwen2.5-7B-Instruct with QLoRA, for routing + search query (Phase 5). Made for a Kaggle T4 GPU.

    pip install -q -U "transformers>=4.44" "peft>=0.12" "bitsandbytes>=0.43" "accelerate>=0.33"
    python ft_train_model_b.py --limit 40 --eval-limit 10   # a quick check (about 10 minutes): it runs, and how long a step takes
    python ft_train_model_b.py                               # train 1 epoch, then check the dev examples
    python ft_train_model_b.py --eval-only                   # check the dev examples again with the saved adapter
    python ft_train_model_b.py --eval-only --adapter <finished run>/model_b/adapter --eval-file routing_test_short.jsonl
                                                             # Model B on the routing test set -> test_replies.jsonl
    python ft_train_model_b.py --resume-from /kaggle/input/<last run's output>/model_b   # the second run

Needs model_b_train.jsonl and model_b_dev.jsonl (made by `scripts/ft_model_b.py build`) in --data. Stands alone: it
does not import medassist, so only this file and the two data files go to Kaggle.

Each example is the app's triage input followed by the JSON answer. Only the answer is learned (the prompt's tokens
get label -100). A checkpoint is saved every --save-every steps; running again with the same --out carries on from the
last one. The result is a LoRA adapter (about 160 MB) in --out/adapter, not a full model.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

ROUTES = ("emergency", "ra", "ra_possible", "see_doctor", "self_care")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def encode(tokenizer, messages: list[dict], max_len: int) -> dict | None:
    """input_ids + labels where only the final assistant answer is learned. None if it does not fit in max_len."""
    prompt = tokenizer.apply_chat_template(messages[:-1], tokenize=True, add_generation_prompt=True, return_dict=False)
    full = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=False)
    if list(full[:len(prompt)]) != list(prompt):
        raise ValueError("The chat template does not put the prompt first; label masking would be wrong")
    if len(full) > max_len:
        return None
    full = list(full)
    return {"input_ids": full, "attention_mask": [1] * len(full),
            "labels": [-100] * len(prompt) + full[len(prompt):]}


def parse_answer(text: str) -> dict | None:
    """The JSON object in the model's reply, or None."""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        data = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def score(rows: list[dict], replies: list[str]) -> dict:
    """Route accuracy, missed emergencies and broken replies, overall and per language."""
    out = {"n": len(rows), "broken": 0, "right": 0, "missed_emergencies": 0, "emergencies": 0,
           "per_lang": Counter(), "per_lang_n": Counter(), "confusion": Counter()}
    for row, reply in zip(rows, replies):
        want = row["route"]
        got = (parse_answer(reply) or {}).get("route")
        if got not in ROUTES:
            out["broken"] += 1
        out["per_lang_n"][row["lang"]] += 1
        if got == want:
            out["right"] += 1
            out["per_lang"][row["lang"]] += 1
        else:
            out["confusion"][f"{want} -> {got}"] += 1
        if want == "emergency":
            out["emergencies"] += 1
            out["missed_emergencies"] += got != "emergency"
    return out


def eval_rows(dev: list[dict], limit: int, seed: int = 0) -> list[dict]:
    """Every dev emergency (none may be missed), plus a random spread of the rest, up to `limit` in all."""
    emergencies = [r for r in dev if r["route"] == "emergency"]
    rest = [r for r in dev if r["route"] != "emergency"]
    random.Random(seed).shuffle(rest)
    if limit <= len(emergencies):
        return random.Random(seed).sample(emergencies, limit)
    return emergencies + rest[:limit - len(emergencies)]


def load_model(base: str, adapter: str | None = None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                               bnb_4bit_compute_dtype=torch.float16)  # T4 has no bfloat16
    tok = AutoTokenizer.from_pretrained(base)
    # Spread the layers over every GPU (Kaggle's T4 x2 gives 2 x 15 GB): one T4 is too small for 7B + its 152k-word
    # output layer on 1,700-token examples.
    gpus = torch.cuda.device_count()
    model = AutoModelForCausalLM.from_pretrained(
        base, quantization_config=quant, dtype=torch.float16, device_map="auto" if gpus > 1 else {"": 0},
        max_memory={i: "11GiB" if i == 0 else "14GiB" for i in range(gpus)} if gpus > 1 else None)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    return tok, model


def train(args) -> bool:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import DataCollatorForSeq2Seq, Trainer, TrainerCallback, TrainingArguments

    tok, model = load_model(args.base)
    rows = read_jsonl(Path(args.data) / "model_b_train.jsonl")
    random.Random(0).shuffle(rows)
    if args.limit:
        rows = rows[:args.limit]
    encoded = [e for e in (encode(tok, r["messages"], args.max_len) for r in rows) if e]
    print(f"Training on {len(encoded)} examples ({len(rows) - len(encoded)} longer than {args.max_len} tokens left out)."
          f" Longest: {max(len(e['input_ids']) for e in encoded)} tokens.", flush=True)

    # Not prepare_model_for_kbit_training: it copies the 545M-parameter input and output layers to float32 (+4 GB).
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=args.rank, lora_alpha=args.rank * 2, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()

    out = Path(args.out)
    steps = max(1, math.ceil(len(encoded) / args.accum * args.epochs))
    targs = TrainingArguments(
        output_dir=str(out / "checkpoints"), num_train_epochs=args.epochs, per_device_train_batch_size=1,
        gradient_accumulation_steps=args.accum, learning_rate=args.lr, lr_scheduler_type="cosine", warmup_steps=max(1, round(steps * 0.03)),
        fp16=True, logging_steps=10, save_steps=args.save_every, save_total_limit=2, report_to="none",
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="paged_adamw_8bit", remove_unused_columns=False, dataloader_num_workers=2)
    trainer = Trainer(model=model, args=targs, train_dataset=encoded,
                      data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100))
    t0 = time.time()

    class StopInTime(TrainerCallback):
        """Save and stop before Kaggle's 12-hour limit; the next run carries on from here."""

        def on_step_end(self, targs, state, control, **kw):
            if args.max_hours and time.time() - t0 > args.max_hours * 3600:
                control.should_save = control.should_training_stop = True
            return control

    trainer.add_callback(StopInTime())
    has_checkpoint = any((out / "checkpoints").glob("checkpoint-*"))
    if has_checkpoint:
        print("Carrying on from the last checkpoint.", flush=True)
    trainer.train(resume_from_checkpoint=has_checkpoint or None)
    hours = (time.time() - t0) / 3600
    if trainer.state.global_step < trainer.state.max_steps:
        print(f"Stopped at step {trainer.state.global_step} of {trainer.state.max_steps} after {hours:.1f} hours and "
              "saved a checkpoint. Run again with this output as input to carry on.", flush=True)
        return False
    model.save_pretrained(out / "adapter")
    tok.save_pretrained(out / "adapter")
    print(f"Saved the adapter to {out / 'adapter'} after {hours:.1f} hours.", flush=True)
    del trainer, model
    torch.cuda.empty_cache()
    return True


def evaluate(args) -> None:
    import torch

    adapter = Path(args.adapter) if args.adapter else Path(args.out) / "adapter"
    Path(args.out).mkdir(parents=True, exist_ok=True)
    tok, model = load_model(args.base, str(adapter))
    model.eval()
    if args.eval_file:  # e.g. the routing test set: every row, in order
        rows = read_jsonl(Path(args.eval_file))
    else:
        rows = eval_rows(read_jsonl(Path(args.data) / "model_b_dev.jsonl"), args.eval_limit)
    replies = []
    t0 = time.time()
    for i, row in enumerate(rows, 1):
        ids = tok.apply_chat_template(row["messages"][:-1], add_generation_prompt=True, return_tensors="pt",
                                      return_dict=False).to(0)
        with torch.no_grad():
            gen = model.generate(ids, max_new_tokens=300, do_sample=False, pad_token_id=tok.eos_token_id)
        replies.append(tok.decode(gen[0, ids.shape[1]:], skip_special_tokens=True))
        if i % 25 == 0 or i == len(rows):
            print(f"  checked {i}/{len(rows)} ({(time.time() - t0) / i:.1f} s each)", flush=True)
    s = score(rows, replies)
    what = Path(args.eval_file).name if args.eval_file else f"all {s['emergencies']} dev emergencies + a random spread"
    print(f"\nCheck on {s['n']} examples ({what}), Model B alone, before the app's fixed phrases:")
    print(f"  Missed emergencies: {s['missed_emergencies']} of {s['emergencies']}   (must be 0)")
    print(f"  Right route:        {s['right'] / s['n']:.1%}")
    print(f"  Broken replies:     {s['broken']}")
    print("  Right route per language: " + "  ".join(
        f"{lang} {s['per_lang'][lang] / n:.1%}" for lang, n in sorted(s["per_lang_n"].items())))
    if s["confusion"]:
        print("  Wrong routes (wanted -> got): " + ", ".join(f"{k} {v}" for k, v in s["confusion"].most_common()))
    report = Path(args.out) / ("test_replies.jsonl" if args.eval_file else "dev_check.jsonl")
    report.write_text("".join(json.dumps({"id": r.get("id"), "lang": r["lang"], "want": r["route"], "question": r["messages"][-2]["content"],
                                          "reply": rep}, ensure_ascii=False) + "\n" for r, rep in zip(rows, replies)),
                      encoding="utf-8")
    print(f"  Every reply is in {report}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/kaggle/input/medassist-model-b", help="folder with the two .jsonl files")
    ap.add_argument("--out", default="/kaggle/working/model_b")
    ap.add_argument("--base", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--epochs", type=float, default=1)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--accum", type=int, default=16, help="examples per optimizer step")
    ap.add_argument("--max-len", type=int, default=2560, help="tokens; examples are about 1,600")
    ap.add_argument("--save-every", type=int, default=50, help="optimizer steps between checkpoints")
    ap.add_argument("--limit", type=int, help="train on only this many examples (a quick check)")
    ap.add_argument("--eval-limit", type=int, default=250, help="dev examples to check after training")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--adapter", help="the trained adapter folder (default: --out/adapter), e.g. a finished run's output")
    ap.add_argument("--eval-file", help="check this file (same format, e.g. routing_test_short.jsonl) instead of dev")
    ap.add_argument("--max-hours", type=float, default=10.5,
                    help="save and stop after this long (Kaggle stops a run at 12 hours); run again to carry on")
    ap.add_argument("--resume-from", help="a previous run's output folder (holding checkpoints/) to carry on from")
    args = ap.parse_args()
    if args.resume_from and not args.eval_only:
        import shutil

        src = Path(args.resume_from) / "checkpoints"
        last = max(src.glob("checkpoint-*"), key=lambda d: int(d.name.split("-")[1]))
        shutil.copytree(last, Path(args.out) / "checkpoints" / last.name, dirs_exist_ok=True)
        print(f"Carrying on from {last}", flush=True)
    if args.eval_only or train(args):
        evaluate(args)


if __name__ == "__main__":
    main()
