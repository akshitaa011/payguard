# PayGuard GraphRAG

Multi-agent payment fraud and seller-risk investigation engine combining SQL velocity features, heterogeneous entity-graph signals, GraphRAG policy retrieval, and an automated safety/evaluation harness.

## Architecture

- **SQL Feature Store (`src/payguard/data/store.py`)**: SQLite-backed transaction and policy store with indexed 1h/24h velocity, device-sharing, and merchant dispute-rate queries.
- **Entity Graph & GraphRAG (`src/payguard/graph/`)**: Heterogeneous `User–Card–Device–IP–Merchant` graph with 2-hop neighborhood traversal, fraud-ring detection, and BM25 policy retrieval fused with graph signals.
- **Safety Guardrails (`src/payguard/safety/guardrails.py`)**: PII redaction (email, card, phone, SSN) and prompt-injection detection/sanitization prior to LLM reasoning.
- **Multi-Agent Orchestrator (`src/payguard/agents/`)**: Triage, SQL/Graph tool execution, policy retrieval, and structured JSON decisioning with pluggable inference (`LocalCalibratedReasoner` offline or `OpenAICompatibleClient` for vLLM/OpenAI).
- **Evaluation & Ablations (`src/payguard/eval/`)**: Measures Precision, Recall, F1, PR-AUC, p50/p95 latency, cost per 1k investigations, tool reliability, regional FPR parity gap, and prompt-injection defense rate.
- **QLoRA Fine-Tuning (`training/finetune_qlora.py`)**: Exports investigation traces and fine-tunes open-source causal LMs (e.g., `Qwen2.5-3B-Instruct`) with 4-bit QLoRA via PyTorch and Hugging Face PEFT.

## Quickstart

```bash
python -m pytest
python scripts/run_demo.py --n-transactions 400
```
