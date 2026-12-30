# PayGuard

Modular multi-stage payment fraud and seller-risk investigation pipeline combining point-in-time SQL velocity features, incremental entity-graph signals, graph-enhanced BM25 policy retrieval, and an automated safety/evaluation harness.

## Architecture

- **Point-in-Time SQL Feature Store (`src/payguard/data/store.py`)**: SQLite-backed transaction and policy store computing 1h/24h velocity, device-sharing, and merchant dispute-rate queries strictly over transactions preceding the target timestamp.
- **Incremental Entity Graph & Graph-Enhanced BM25 (`src/payguard/graph/`)**: Heterogeneous `User–Card–Device–IP–Merchant` graph with 2-hop fraud-ring detection (excluding merchant hubs) and BM25 policy retrieval augmented with graph-derived context.
- **Safety Guardrails (`src/payguard/safety/guardrails.py`)**: Regex-based PII redaction (email, card, phone, SSN) and prompt-injection detection/sanitization prior to model inference.
- **Multi-Stage Investigation Pipeline (`src/payguard/agents/`)**: Sequential `Triage -> SQL/Graph Evidence -> Policy Retrieval -> Decision` pipeline with typed tool execution, automatic selection between `RuleBasedBaselineReasoner` (offline) and `OpenAICompatibleClient` (when `llm_base_url` is configured), and automatic fallback on LLM transport/JSON/schema errors.
- **Chronological Evaluation & Ablations (`src/payguard/eval/`)**: Sorts transactions by `timestamp_epoch`, splits 50/50 into `history_slice` and `eval_slice`, and processes `eval_slice` in same-timestamp batches with unlabeled incremental graph updates. Compares `linear_sql_classifier`, `baseline`, `bm25_rag`, and `graph_enhanced_bm25` across Precision, Recall, F1, `false_positive_rate`, `average_precision`, confusion matrix, p50/p95 latency, cost per 1k investigations, tool reliability, regional FPR parity gap, and prompt-injection defense rate over multiple seeds.
- **QLoRA Fine-Tuning (`training/finetune_qlora.py`)**: Exports leak-free chronological traces, masks prompt tokens (`-100`) so loss is computed only on assistant responses, evaluates causal-LM validation loss on a disjoint 85/15 split, and saves both the LoRA adapter and tokenizer (downstream fraud precision/recall/F1/`average_precision` must be evaluated separately against held-out fraud labels via `OpenAICompatibleClient`).

## Quickstart

```bash
python -m pytest
python scripts/run_demo.py --n-transactions 400 --seeds 42 7 99
```

## Limitations & Future Work

- **Synthetic Data**: The built-in generator validates pipeline behavior, temporal integrity, and relative ablations; synthetic metrics do not constitute evidence of real-world fraud detection performance (plug in IEEE-CIS Fraud Detection or PaySim for real-data evaluation).
- **Retrieval**: Policy retrieval currently uses BM25 + graph-derived query expansion; dense vector embeddings can be added alongside BM25 for semantic policy matching.
- **Guardrails**: Injection detection uses regex patterns and should be paired with a classifier-based guardrail for production traffic.
