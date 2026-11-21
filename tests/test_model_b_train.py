"""Model B's Kaggle training script: only the answer is learned, and the dev check counts missed emergencies."""
import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "ft_train_model_b", Path(__file__).resolve().parents[1] / "scripts" / "ft_train_model_b.py")
tm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tm)


class FakeTokenizer:
    """One token per character, with a Qwen-like layout: each turn is '<role>content|'."""

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False, return_dict=False):
        text = "".join(f"<{m['role']}>{m['content']}|" for m in messages) + ("<assistant>" if add_generation_prompt else "")
        return [ord(c) for c in text]


MSGS = [{"role": "system", "content": "rules"}, {"role": "user", "content": "hi"},
        {"role": "assistant", "content": '{"route": "self_care"}'}]


def test_only_the_answer_is_learned():
    e = tm.encode(FakeTokenizer(), MSGS, 1000)
    learned = "".join(chr(t) for t, lab in zip(e["input_ids"], e["labels"]) if lab != -100)
    assert learned == '{"route": "self_care"}|'
    assert tm.encode(FakeTokenizer(), MSGS, 10) is None  # too long: left out, not cut


def test_the_dev_check_keeps_every_emergency_and_counts_misses():
    dev = [{"route": "emergency", "lang": "en"}] * 3 + [{"route": "self_care", "lang": "ar"}] * 20
    rows = tm.eval_rows(dev, 8)
    assert len(rows) == 8 and sum(r["route"] == "emergency" for r in rows) == 3
    replies = ['{"route": "emergency"}', '{"route": "see_doctor"}', "not json"] + ['x {"route": "self_care"} y'] * 5
    s = tm.score(rows, replies)
    assert s["missed_emergencies"] == 2 and s["broken"] == 1 and s["right"] == 6
