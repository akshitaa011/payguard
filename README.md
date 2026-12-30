# PayGuard

Modular multi-stage payment fraud and seller-risk investigation pipeline combining point-in-time SQL velocity features, incremental entity-graph signals, graph-enhanced BM25 policy retrieval, and an automated safety/evaluation harness.

## Architecture

- **Point-in-Time SQL Feature Store (`src/payguard/data/store.py`)**: SQLite-backed transaction and policy store computing 1h/24h velocity, device-sharing, and merchant dispute-rate queries strictly over transactions preceding the target timestamp.
- **Incremental Entity Graph & Graph-Enhanced BM25 (`src/payguard/graph/`)**: Heterogeneous `User–Card–Device–IP–Merchant` graph with 2-hop fraud-ring detection (excluding merchant hubs) and BM25 policy retrieval augmented with graph-derived context.
- **Safety Guardrails (`src/payguard/safety/guardrails.py`)**: Regex-based PII redaction (email, card, phone, SSN) and prompt-injection detection/sanitization prior to model inference.
- **Multi-Stage Investigation Pipeline (`src/payguard/agents/`)**: Sequential `Triage -> SQL/Graph Evidence -> Policy Retrieval -> Decision` pipeline with typed tool execution, automatic selection between `RuleBasedBaselineReasoner` (offline) and `OpenAICompatibleClient` (when `llm_base_url` is configured), and automatic fallback on LLM transport/JSON errors.
- **Chronological Evaluation & Ablations (`src/payguard/eval/`)**: Uses a strict chronological split (`history` vs. `eval_slice`) with incremental unlabeled graph updates to compare `baseline`, `bm25_rag`, and `graph_enhanced_bm25` on Precision, Recall, F1, PR-AUC, p50/p95 latency, cost per 1k investigations, tool reliability, regional FPR parity gap, and prompt-injection defense rate.
- **QLoRA Fine-Tuning (`training/finetune_qlora.py`)**: Exports leak-free investigation traces with ground-truth supervision labels and fine-tunes open-source causal LMs (e.g., `Qwen2.5-3B-Instruct`) with 4-bit QLoRA via PyTorch and Hugging Face PEFT.

## Quickstart

```bash
python -m pytest
python scripts/run_demo.py --n-transactions 400
```

## Limitations & Future Work

- **Synthetic Data**: The built-in generator validates pipeline behavior, temporal integrity, and relative ablations; synthetic metrics do not constitute evidence of real-world fraud detection performance (plug in IEEE-CIS Fraud Detection or PaySim for real-data evaluation).
- **Retrieval**: Policy retrieval currently uses BM25 + graph-derived query expansion; dense vector embeddings can be added alongside BM25 for semantic policy matching.
- **Guardrails**: Injection detection uses regex patterns and should be paired with a classifier-based guardrail for production traffic.
