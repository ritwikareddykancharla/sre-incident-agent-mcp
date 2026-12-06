# Architecture — Autonomous SRE Incident Investigation Agent (`sre-incident-agent-mcp`)

## System Overview

![System & Data-Flow Architecture](docs/architecture.svg)

`sre-incident-agent-mcp` separates **read-only multi-signal incident investigation** from **human-gated production remediation** across four core layers:

1. **Domain Operational Knowledge Base (`sql/schema.sql`, `backend/app/runbook_kb.py`)**
   - Stores 20 SRE runbooks, service dependency maps, and historical postmortems covering 6 major production failure classes (bad canary deploys, Aurora/PgBouncer DB pool exhaustion, Redis cache stampedes, Kafka lag/poison pills, Kubernetes OOMKills/config regressions, and TLS/DNS/gRPC cascades).
   - Embedded into 256-dim normalized vectors with Amazon Titan Embeddings V2 and indexed in PostgreSQL (`pgvector` HNSW cosine index + `tsvector` GIN full-text index).
   - Executes Reciprocal Rank Fusion (`RRF, k=60`) across dense semantic similarity and lexical BM25 ranking so exact error codes (`ExitCode=137`, `cl_waiting`, `x509`) and semantic symptoms fuse cleanly.

2. **Read/Write-Isolated FastMCP Tool Server (`backend/app/mcp_server.py`)**
   - Built on `fastmcp.FastMCP("sre-reliability-mcp")`.
   - **Read-only tools:** `get_service_topology`, `query_service_metrics`, `get_recent_deployments`, `search_error_logs`, `search_runbooks`.
   - **Human-gated write tool:** `propose_remediation` mints a `PENDING_SRE_APPROVAL` ticket and never mutates production state autonomously. Any attempt to invoke a destructive action (`rollback`, `scale`, `drain`, `restart`, `failover`) without an approved ticket raises `ToolWriteGateError`.

3. **Compiled LangGraph Incident RCA Harness (`backend/app/agent.py`)**
   - 4-node compiled `StateGraph` (`MemorySaver` / `PostgresSaver`):
     `ingest_alert -> correlate_telemetry_and_deploys -> retrieve_runbooks -> synthesize_rca_and_gate`.
   - Synthesizes a strict Pydantic v2 `IncidentRCA` with Claude Haiku 4.5 on AWS Bedrock, enforces `requires_human_approval=True`, and pauses execution on `langgraph.types.interrupt()`.
   - On-call engineers resume the thread via `Command(resume={"approved": bool, "reviewer": str, "notes": str})` to approve or reject the remediation proposal.

4. **Observability & Serverless Deployment (`backend/app/observability.py`, `backend/lambda_handler.py`)**
   - Instruments every LangGraph node, FastMCP tool call, and Bedrock generation with Langfuse + OpenTelemetry attributes (`session_id = incident_id`, `gen_ai.*`, `sre.mcp_tool`, `sre.write_gate`).
   - Deployed serverless on AWS CloudFront (S3 OAC for static UI/Excalidraw diagrams + Python 3.12 Lambda Function URL for `/api/*`) with the account-wide Bedrock rate-limiter Lambda Layer attached.

## Execution Sequence

![Incident RCA & Approval Sequence](docs/sequence_diagram.svg)
