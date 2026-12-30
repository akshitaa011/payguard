"""QLoRA fine-tuning script for open-source risk-reasoning models (PyTorch + Hugging Face PEFT)."""

import argparse
from itertools import groupby
import json
from pathlib import Path
from typing import Any

from payguard.agents.orchestrator import DECISION_SYSTEM_PROMPT, RiskInvestigationOrchestrator
from payguard.agents.tools import ToolRegistry
from payguard.data.generator import generate_synthetic_dataset
from payguard.data.store import TransactionStore
from payguard.graph.entity_graph import EntityGraph
from payguard.graph.graph_rag import GraphRAGRetriever


def export_sft_dataset(output_path: Path, n_transactions: int = 300) -> int:
    records, policies = generate_synthetic_dataset(n_transactions=n_transactions, seed=42)
    records.sort(key=lambda r: r.timestamp_epoch)

    store = TransactionStore(":memory:")
    store.load_transactions(records)
    store.load_policies(policies)
    graph = EntityGraph()
    retriever = GraphRAGRetriever(policies)
    orchestrator = RiskInvestigationOrchestrator(ToolRegistry(store, graph, retriever))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output_path.open("w", encoding="utf-8") as fh:
        for _, batch in groupby(records, key=lambda r: r.timestamp_epoch):
            tx_batch = list(batch)
            for tx in tx_batch:
                decision = orchestrator.investigate(tx, mode="graph_enhanced_bm25")
                ev = decision.evidence
                prompt_payload = {
                    "tx_id": tx.tx_id,
                    "sql_features": ev.sql_features if ev else {},
                    "graph_signals": ev.graph_signals if ev else {},
                    "retrieved_policies": ev.retrieved_policies if ev else [],
                }
                # 0.92 and 0.08 are synthetic label mappings for SFT formatting, not calibrated probabilities.
                target = {
                    "risk_score": 0.92 if tx.is_fraud else 0.08,
                    "category": tx.fraud_pattern.value,
                    "rationale": decision.rationale,
                    "cited_evidence": decision.cited_evidence,
                }
                sample = {
                    "messages": [
                        {"role": "system", "content": DECISION_SYSTEM_PROMPT},
                        {"role": "user", "content": json.dumps(prompt_payload)},
                        {"role": "assistant", "content": json.dumps(target)},
                    ]
                }
                fh.write(json.dumps(sample) + "\n")
                count += 1
            for tx in tx_batch:
                graph.add_transaction(tx, reveal_label=True)
    store.close()
    return count


def split_train_val(dataset: Any, train_ratio: float = 0.85) -> tuple[Any, Any]:
    n = len(dataset)
    if n < 2:
        raise ValueError(f"Dataset must contain at least 2 records for a disjoint train/val split, got {n}.")
    split_idx = min(n - 1, max(1, int(n * train_ratio)))
    return dataset.select(range(split_idx)), dataset.select(range(split_idx, n))


def build_prompt_masked_sample(
    messages: list[dict[str, str]],
    tokenizer: Any,
    max_length: int = 1024,
) -> dict[str, list[int]]:
    prompt_text = tokenizer.apply_chat_template(
        messages[:-1], tokenize=False, add_generation_prompt=True
    )
    full_text = tokenizer.apply_chat_template(messages, tokenize=False)
    prompt_ids = tokenizer(prompt_text, truncation=True, max_length=max_length)["input_ids"]
    full = tokenizer(full_text, truncation=True, max_length=max_length)
    mask_len = min(len(prompt_ids), len(full["input_ids"]))
    labels = [-100] * mask_len + full["input_ids"][mask_len:]
    return {
        "input_ids": full["input_ids"],
        "attention_mask": full["attention_mask"],
        "labels": labels,
    }


class _AssistantOnlyCollator:
    """Pads variable-length sequences and masks padding tokens with -100."""

    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = pad_token_id

    def pad_batch(self, features: list[dict[str, list[int]]]) -> dict[str, list[list[int]]]:
        max_len = max(len(f["input_ids"]) for f in features)
        input_ids, attention_mask, labels = [], [], []
        for f in features:
            pad_len = max_len - len(f["input_ids"])
            input_ids.append(f["input_ids"] + [self.pad_token_id] * pad_len)
            attention_mask.append(f["attention_mask"] + [0] * pad_len)
            labels.append(f["labels"] + [-100] * pad_len)
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        import torch

        padded = self.pad_batch(features)
        return {
            "input_ids": torch.tensor(padded["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(padded["attention_mask"], dtype=torch.long),
            "labels": torch.tensor(padded["labels"], dtype=torch.long),
        }


def train_qlora(model_name: str, dataset_path: Path, output_dir: Path, epochs: int = 2) -> dict[str, float]:
    """Fine-tune with QLoRA and report causal-LM validation loss (not downstream fraud metrics)."""
    import torch
    from datasets import load_dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        Trainer,
        TrainingArguments,
    )

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
    )
    model = prepare_model_for_kbit_training(model)

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)

    ds = load_dataset("json", data_files=str(dataset_path), split="train")
    train_ds, val_ds = split_train_val(ds, train_ratio=0.85)

    tokenized_train = train_ds.map(
        lambda row: build_prompt_masked_sample(row["messages"], tokenizer),
        remove_columns=train_ds.column_names,
    )
    tokenized_val = val_ds.map(
        lambda row: build_prompt_masked_sample(row["messages"], tokenizer),
        remove_columns=val_ds.column_names,
    )

    args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        bf16=torch.cuda.is_available(),
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        report_to="none",
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_val,
        data_collator=_AssistantOnlyCollator(pad_token_id=tokenizer.pad_token_id),
    )
    trainer.train()
    # Note: eval_loss measures language-model fit on assistant tokens, not fraud precision/recall/F1.
    eval_metrics = trainer.evaluate()

    model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    return {k: float(v) for k, v in eval_metrics.items() if isinstance(v, (int, float))}


def main() -> None:
    parser = argparse.ArgumentParser(description="Export SFT traces or run QLoRA fine-tuning.")
    parser.add_argument("--export-only", action="store_true")
    parser.add_argument("--dataset", type=Path, default=Path("artifacts/sft_traces.jsonl"))
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/qlora-payguard"))
    args = parser.parse_args()

    n = export_sft_dataset(args.dataset)
    print(f"Exported {n} SFT training traces to {args.dataset}")
    if not args.export_only:
        metrics = train_qlora(args.model, args.dataset, args.output_dir)
        print("Causal-LM validation metrics (evaluate fraud F1/AP separately):", json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
