"""QLoRA fine-tuning script for open-source risk-reasoning models (PyTorch + Hugging Face PEFT)."""

import argparse
from itertools import groupby
import json
from pathlib import Path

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
                # Ground supervision targets in ground-truth labels rather than heuristic scores.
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


def train_qlora(model_name: str, dataset_path: Path, output_dir: Path, epochs: int = 2) -> None:
    import torch
    from datasets import load_dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        DataCollatorForLanguageModeling,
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

    def tokenize_row(row: dict) -> dict:
        text = tokenizer.apply_chat_template(row["messages"], tokenize=False)
        return tokenizer(text, truncation=True, max_length=1024)

    tokenized = ds.map(tokenize_row, remove_columns=ds.column_names)
    args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        bf16=torch.cuda.is_available(),
        logging_steps=10,
        save_strategy="epoch",
        report_to="none",
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tokenized,
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
    )
    trainer.train()
    model.save_pretrained(str(output_dir))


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
        train_qlora(args.model, args.dataset, args.output_dir)


if __name__ == "__main__":
    main()
