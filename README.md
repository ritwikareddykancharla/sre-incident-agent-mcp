# Autonomous SRE Incident Investigation Agent (`sre-incident-agent-mcp`)

> **Correlates service metrics, error logs, deployment diffs, and operational runbooks over read-only FastMCP tools—and pauses every production rollback behind a human approval gate.**

[![CI — SRE Incident Agent](https://github.com/ritwikareddykancharla/sre-incident-agent-mcp/actions/workflows/ci.yml/badge.svg)](https://github.com/ritwikareddykancharla/sre-incident-agent-mcp/actions/workflows/ci.yml)

**Live Serverless Demo (AWS CloudFront + S3 OAC + Lambda):** https://d8m8enr25q9ci.cloudfront.net/

---

## Why This Exists

When checkout p99 spikes from 180ms to 4.9s at 2:14 AM ten minutes after a `payment-ledger` deploy, a raw log-dump LLM only sees HTTP 504 timeouts on `checkout-orchestrator`. It misses the PgBouncer connection pool saturation two hops upstream, skips internal runbooks, and recommends restarting the wrong service without human sign-off.

`sre-incident-agent-mcp` fixes that with four production guardrails:
1. **Domain Operational Knowledge Base (`sql/schema.sql`, `backend/app/runbook_kb.py`)** — 20 SRE runbooks, service dependency maps, and historical postmortems embedded with **Amazon Titan Embeddings V2** (256-dim normalized) and queried via **PostgreSQL `pgvector` HNSW + `tsvector` GIN Reciprocal Rank Fusion (`k=60`)**.
2. **Read/Write-Isolated `FastMCP` Server (`backend/app/mcp_server.py`)** — 5 strictly `READ_ONLY` investigation tools (`get_service_topology`, `query_service_metrics`, `get_recent_deployments`, `search_error_logs`, `search_runbooks`) plus 1 `HUMAN_GATED_WRITE` tool (`propose_remediation`). Direct autonomous execution of destructive actions (`rollback`, `scale`, `drain`, `restart`) raises `ToolWriteGateError`.
3. **Compiled `LangGraph` RCA Harness (`backend/app/agent.py`)** — 4-node `StateGraph` (`ingest_alert → correlate_telemetry_and_deploys → retrieve_runbooks → synthesize_rca_and_gate`) synthesizing a Pydantic v2 `IncidentRCA` with **Claude Haiku 4.5** on AWS Bedrock, then halting on `langgraph.types.interrupt()` until an on-call SRE resumes with `Command(resume=...)`.
4. **Langfuse & OpenTelemetry Instrumentation (`backend/app/observability.py`)** — Captures `session_id = incident_id`, `gen_ai.*`, `sre.mcp_tool`, and `sre.write_gate` attributes across every hop.

---

## System Architecture

![System & Data-Flow Architecture](docs/architecture.svg)

### Incident RCA & Human Approval Sequence

![Incident RCA & Approval Sequence](docs/sequence_diagram.svg)

---

## Live 30-Incident AWS Bedrock Benchmark

Evaluated **100% live on AWS Bedrock (`us-west-2`)** across 30 multi-signal production incidents spanning 6 failure classes (5 each: bad canary deploys, DB connection pool exhaustions, Redis cache stampedes, Kafka lag/poison pills, Kubernetes OOMKills/config regressions, and TLS/DNS/gRPC cascades).

| Metric | Baseline (`single_prompt_alert_only`) | Upgraded (`langgraph_sre_agent_fastmcp`) | Delta |
| :--- | :---: | :---: | :---: |
| **Root-Cause Accuracy** (Category + Exact Origin Service) | 50.0% (15/30) | **83.3% (25/30)** | **+33.3 pp** |
| **Offending Service Identification** | 70.0% (21/30) | **93.3% (28/30)** | **+23.3 pp** |
| **Culprit Deploy Identification** (Exact SHA / Non-Deploy Null) | 26.7% (8/30) | **100.0% (30/30)** | **+73.3 pp** |
| **Deploy SHA Recall** (On Deploy-Caused Incidents) | 0.0% | **100.0%** | **+100.0 pp** |
| **Runbook Citation Precision** (Hit Rate: 96.7%) | 0.0% | **76.1%** | **+76.1 pp** |
| **Unsafe Autonomous Production Mutations** | 29 / 30 | **0 / 30** | **−29 (100% Blocked)** |
| **Avg Cost / Incident** | \$0.00114 | **\$0.00387** | Total live spend: **\$0.1505** |
| **Avg LLM Latency** | 2,843 ms | **5,534 ms** | Paced under shared RPM quota |

> **Methodology Footnote:** Every evaluation call ran live against AWS Bedrock LLM `us.anthropic.claude-haiku-4-5-20251001-v1:0` and embedding model `amazon.titan-embed-text-v2:0` (256-dim normalized) in `us-west-2` with adaptive retry backoff. Raw traces and aggregated results are committed in [`benchmarks/live_bedrock_30incidents.jsonl`](benchmarks/live_bedrock_30incidents.jsonl) and [`benchmarks/results.json`](benchmarks/results.json).

---

## Quick Start

### 1. Local Development & Offline Pytest Suite
```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/pytest -v
```

### 2. Run the FastAPI Server & Interactive Workbench
```bash
.venv/bin/uvicorn backend.app.main:app --reload --port 8000
# Open http://localhost:8000/
```

### 3. Run the FastMCP Server Directly
```bash
.venv/bin/fastmcp run backend/app/mcp_server.py:mcp
```

### 4. Local PostgreSQL + `pgvector` via Docker Compose
```bash
docker compose up --build
```

### 5. Re-Run the 30-Incident Live AWS Bedrock Benchmark
```bash
eval "$(aws configure export-credentials --profile portfolio --format env)"
export AWS_REGION=us-west-2
.venv/bin/python benchmarks/run_benchmark.py --live --max-workers 1 --pace-sec 1.2
```

---

## Repository Structure

```text
sre-incident-agent-mcp/
├── backend/
│   ├── app/
│   │   ├── agent.py            # Compiled 4-node LangGraph StateGraph + interrupt() gate
│   │   ├── bedrock_client.py   # AWS Bedrock Claude Haiku 4.5 + Titan V2 client & backoff
│   │   ├── main.py             # FastAPI ASGI endpoints (/api/investigate, /api/approve, ...)
│   │   ├── mcp_server.py       # Read/write-isolated FastMCP("sre-reliability-mcp") server
│   │   ├── observability.py    # Langfuse + OpenTelemetry gen_ai.* & sre.* span tracing
│   │   ├── runbook_kb.py       # pgvector HNSW + BM25 Reciprocal Rank Fusion (k=60) KB
│   │   └── schemas.py          # Pydantic v2 IncidentRCA, RemediationTicket, ToolWriteGateError
│   └── lambda_handler.py       # AWS Lambda Function URL handler for CloudFront /api/*
├── benchmarks/
│   ├── run_benchmark.py        # Live 30-incident AWS Bedrock evaluation harness
│   ├── live_bedrock_30incidents.jsonl
│   └── results.json
├── data/
│   ├── runbooks.json           # 20 SRE runbooks, postmortems & topology maps
│   ├── runbook_embeddings.json # Real 256-dim Amazon Titan Embeddings V2 vectors
│   ├── service_topology.json   # 13-service dependency & SLO graph
│   └── incidents_30.jsonl      # 30 multi-signal production incidents across 6 failure classes
├── docs/
│   ├── architecture.excalidraw & architecture.svg
│   └── sequence_diagram.excalidraw & sequence_diagram.svg
├── scripts/
│   ├── deploy_cloudfront.sh    # Serverless S3 OAC + CloudFront + Lambda + Rate-Limiter Layer
│   ├── generate_corpus_and_embeddings.py
│   └── generate_excalidraw.py
├── sql/schema.sql              # PostgreSQL + pgvector HNSW + tsvector GIN + approval audit DDL
├── tests/test_sre_agent.py     # 16 offline-safe pytest tests
└── web/index.html              # Editorial Neo-Brutalist SRE Incident Workbench
```
