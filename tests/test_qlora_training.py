import sys
from pathlib import Path

import pytest

# Allow importing training/finetune_qlora.py directly in tests.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.finetune_qlora import (
    _AssistantOnlyCollator,
    build_prompt_masked_sample,
    split_train_val,
)


class _FakeDataset:
    def __init__(self, items: list[int]) -> None:
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def select(self, indices: range) -> "_FakeDataset":
        return _FakeDataset([self.items[i] for i in indices])


class _FakeTokenizer:
    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = False,
    ) -> str:
        parts = [f"<{m['role']}>{m['content']}" for m in messages]
        if add_generation_prompt:
            parts.append("<assistant>")
        return " ".join(parts)

    def __call__(self, text: str, truncation: bool = True, max_length: int = 1024) -> dict[str, list[int]]:
        tokens = [abs(hash(tok)) % 1000 + 1 for tok in text.split()[:max_length]]
        return {"input_ids": tokens, "attention_mask": [1] * len(tokens)}


def test_split_train_val_requires_at_least_two_records_and_is_disjoint():
    with pytest.raises(ValueError):
        split_train_val(_FakeDataset([0]))

    train_ds, val_ds = split_train_val(_FakeDataset(list(range(10))), train_ratio=0.85)
    assert len(train_ds) > 0
    assert len(val_ds) > 0
    assert set(train_ds.items).isdisjoint(set(val_ds.items))


def test_prompt_masking_and_padding_labels():
    tokenizer = _FakeTokenizer()
    messages = [
        {"role": "system", "content": "sys instructions"},
        {"role": "user", "content": "tx payload"},
        {"role": "assistant", "content": "risk_score 0.92 escalate"},
    ]
    sample1 = build_prompt_masked_sample(messages, tokenizer)
    prompt_len = len(
        tokenizer(
            tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
        )["input_ids"]
    )

    # System + user prompt tokens are masked with -100; assistant tokens keep input_ids.
    assert all(lbl == -100 for lbl in sample1["labels"][:prompt_len])
    assert sample1["labels"][prompt_len:] == sample1["input_ids"][prompt_len:]
    assert len(sample1["labels"][prompt_len:]) > 0

    # Shorter second sample should have padding tokens masked with -100.
    short_messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "u"},
        {"role": "assistant", "content": "ok"},
    ]
    sample2 = build_prompt_masked_sample(short_messages, tokenizer)
    collator = _AssistantOnlyCollator(pad_token_id=0)
    padded = collator.pad_batch([sample1, sample2])

    assert len(padded["input_ids"][1]) == len(padded["input_ids"][0])
    pad_len = len(padded["input_ids"][0]) - len(sample2["input_ids"])
    assert pad_len > 0
    assert padded["attention_mask"][1][-pad_len:] == [0] * pad_len
    assert padded["labels"][1][-pad_len:] == [-100] * pad_len
