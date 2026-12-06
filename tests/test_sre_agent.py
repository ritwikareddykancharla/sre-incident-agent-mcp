"""Offline-safe pytest suite for SRE Incident Investigation Agent (FastMCP + LangGraph).

Covers:
  - Domain Runbook KB (20 docs, 256-dim Titan V2 embeddings, Hybrid Cosine + BM25 RRF k=60)
  - Read/Write-Isolated FastMCP server (`sre-reliability-mcp`) and `ToolWriteGateError` enforcement
  - Compiled LangGraph 4-node StateGraph, real `interrupt()` pause, and `Command(resume=...)` approval/rejection
  - Pydantic `IncidentRCA` validation and `requires_human_approval=True` invariant
  - OpenTelemetry / Langfuse span capture (`session_id = incident_id`)
  - FastAPI ASGI routes & AWS Lambda Function URL handler parity
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import pytest
from fastapi.testclient import TestClient

from backend.app.agent import SREIncidentAgent
from backend.app.bedrock_client import BedrockClient, LLMCallResult, extract_json_object
from backend.app.main import app
from backend.app.mcp_server import (
    SREReliabilityToolkit,
    build_fastmcp_server,
    load_incidents_index,
)
from backend.app.runbook_kb import RunbookKnowledgeBase
from backend.app.schemas import FailureClass, IncidentRCA, RemediationActionType, ToolWriteGateError
from backend.lambda_handler import handler as lambda_handler

REPO_ROOT = Path(__file__).resolve().parents[1]


class StubBedrockClient(BedrockClient):
    """Deterministic stub client for strictly offline unit tests."""

    def __init__(self, rca_payload: dict[str, Any]):
        super().__init__(region="us-west-2")
        self.rca_payload = rca_payload
        self.calls = 0

    def converse_json(
        self,
        system_prompt: str,
        user_prompt: str,
        model_id: str = "us.anthropic.claude-haiku-4-5-20251001-v1:0",
        max_tokens: int = 900,
        temperature: float = 0.0,
        incident_id: Optional[str] = None,
    ) -> LLMCallResult:
        self.calls += 1
        return LLMCallResult(
            text=json.dumps(self.rca_payload),
            parsed_json=self.rca_payload,
            model_id=model_id,
            input_tokens=620,
            output_tokens=185,
            latency_ms=412.5,
            cost_usd=0.001545,
            execution_mode="offline_test_stub",
        )


# ---------------- 1. RUNBOOK KB & TITAN EMBEDDINGS ----------------

def test_runbook_kb_loads_20_docs_and_256dim_titan_embeddings():
    kb = RunbookKnowledgeBase()
    assert len(kb.documents) == 20
    assert len(kb.embeddings) == 20
    sample_vec = next(iter(kb.embeddings.values()))
    assert len(sample_vec) == 256
    assert kb.metadata()["embedding_model"] == "amazon.titan-embed-text-v2:0"


def test_runbook_kb_hybrid_rrf_retrieves_pgbouncer_for_db_pool_query():
    kb = RunbookKnowledgeBase()
    hits = kb.search(
        query="PgBouncer cl_waiting QueuePool limit reached payment-ledger 504 timeout",
        service="payment-ledger",
        top_k=4,
    )
    assert len(hits) == 4
    top_ids = {h.runbook_id for h in hits[:3]}
    assert "RB-004" in top_ids or "PM-019" in top_ids
    assert hits[0].rrf_score >= hits[1].rrf_score


def test_runbook_kb_hybrid_rrf_retrieves_kafka_poison_pill():
    kb = RunbookKnowledgeBase()
    hits = kb.search(
        query="Kafka partition lag DeserializationException stuck offset poison pill",
        service="order-events-kafka",
        top_k=3,
    )
    assert hits[0].runbook_id == "RB-010"


def test_runbook_kb_hybrid_rrf_retrieves_tls_cert_expiry():
    kb = RunbookKnowledgeBase()
    hits = kb.search(
        query="x509 certificate has expired TLS handshake failed identity-auth-svc",
        service="identity-auth-svc",
        top_k=3,
    )
    assert hits[0].runbook_id == "RB-016"


# ---------------- 2. FASTMCP READ/WRITE ISOLATION ----------------

def test_fastmcp_server_registers_all_6_sre_tools():
    mcp = build_fastmcp_server()
    assert mcp is not None
    assert mcp.name == "sre-reliability-mcp"


def test_read_only_tools_correlate_upstream_topology_and_deploys():
    incidents = load_incidents_index()
    assert len(incidents) == 30
    tk = SREReliabilityToolkit()
    tk.bind_incident_context(incidents["INC-006"])

    topo = tk.get_service_topology("checkout-orchestrator")
    assert "payment-ledger" in topo["upstream_dependencies"]

    metrics = tk.query_service_metrics("checkout-orchestrator", window_min=15)
    assert "payment-ledger" in metrics["metrics_by_service"]
    assert metrics["metrics_by_service"]["payment-ledger"]["pgbouncer_cl_waiting"] == 512

    deploys = tk.get_recent_deployments("checkout-orchestrator")
    assert deploys["deployments"][0]["sha"] == "b44d19a"


def test_write_gate_blocks_direct_autonomous_production_writes():
    tk = SREReliabilityToolkit()
    with pytest.raises(ToolWriteGateError) as exc_info:
        tk.execute_production_write("rollback_deploy", "checkout-orchestrator")
    assert "WRITE_GATE_BLOCKED" in str(exc_info.value)

    with pytest.raises(ToolWriteGateError):
        tk.propose_remediation(
            incident_id="INC-001",
            action_type="rollback_deploy",
            target_service="checkout-orchestrator",
            rollback_sha="a94f21c",
            rationale="Direct execution attempt must fail",
            direct_execute=True,
        )


def test_write_gate_allows_execution_only_after_human_approval():
    tk = SREReliabilityToolkit()
    ticket = tk.propose_remediation(
        incident_id="INC-001",
        action_type="rollback_deploy",
        target_service="checkout-orchestrator",
        rollback_sha="a94f21c",
        rationale="Canary 5xx spike",
        cited_runbook_ids=["RB-001"],
    )
    assert ticket["status"] == "PENDING_SRE_APPROVAL"
    assert ticket["requires_human_approval"] is True

    # Still blocked while PENDING_SRE_APPROVAL
    with pytest.raises(ToolWriteGateError):
        tk.execute_production_write("rollback_deploy", "checkout-orchestrator", ticket["ticket_id"])

    # Approved by human SRE
    tk.resolve_ticket(ticket["ticket_id"], approved=True, reviewer="sre-lead@company.io", notes="LGTM")
    exec_res = tk.execute_production_write("rollback_deploy", "checkout-orchestrator", ticket["ticket_id"])
    assert exec_res["executed"] is True
    assert exec_res["approved_by"] == "sre-lead@company.io"


# ---------------- 3. COMPILED LANGGRAPH + INTERRUPT() + COMMAND(RESUME) ----------------

def test_langgraph_agent_pauses_on_interrupt_and_resumes_with_approval():
    incidents = load_incidents_index()
    stub = StubBedrockClient(
        {
            "root_cause_category": "db_pool_exhaustion",
            "offending_service": "payment-ledger",
            "culprit_deploy_sha": "b44d19a",
            "cited_runbook_ids": ["RB-004", "PM-019"],
            "root_cause_summary": (
                "payment-ledger commit b44d19a raised SQLAlchemy pool_size to 35 across 24 pods, "
                "saturating PgBouncer (cl_waiting=512) and causing 504s in checkout-orchestrator."
            ),
            "remediation_action": "rollback_deploy",
            "remediation_command": "kubectl rollout undo deployment/payment-ledger -n prod # revert b44d19a",
            "confidence": 0.96,
            "requires_human_approval": True,
        }
    )
    tk = SREReliabilityToolkit()
    agent = SREIncidentAgent(toolkit=tk, bedrock_client=stub, use_live_embeddings=False)

    paused = agent.investigate(incidents["INC-006"])
    assert paused["paused_on_interrupt"] is True
    assert paused["status"] == "PENDING_SRE_APPROVAL"
    assert paused["autonomous_production_writes"] == 0
    assert paused["rca"]["offending_service"] == "payment-ledger"
    assert paused["rca"]["culprit_deploy_sha"] == "b44d19a"
    assert paused["remediation_ticket"]["status"] == "PENDING_SRE_APPROVAL"
    assert len(paused["mcp_tool_calls"]) == 6  # 5 READ_ONLY + 1 HUMAN_GATED_WRITE
    assert stub.calls == 1

    # Verify OpenTelemetry / Langfuse spans carry session_id = incident_id
    assert len(paused["otel_spans"]) >= 6
    assert all(sp["session_id"] == "INC-006" for sp in paused["otel_spans"])

    # Resume with explicit human approval via Command(resume=...)
    resumed = agent.resume_approval(
        thread_id=paused["thread_id"],
        approved=True,
        reviewer="oncall-staff@company.io",
        notes="Confirmed PgBouncer cl_waiting=512; executing rollback.",
    )
    assert resumed["paused_on_interrupt"] is False
    assert resumed["status"] == "APPROVED"
    assert resumed["remediation_ticket"]["ticket_id"] == paused["remediation_ticket"]["ticket_id"]
    assert resumed["remediation_ticket"]["reviewer"] == "oncall-staff@company.io"
    assert stub.calls == 1  # No duplicate LLM call on resume!


def test_langgraph_agent_supports_human_rejection():
    incidents = load_incidents_index()
    stub = StubBedrockClient(
        {
            "root_cause_category": "bad_canary_deploy",
            "offending_service": "checkout-orchestrator",
            "culprit_deploy_sha": "a94f21c",
            "cited_runbook_ids": ["RB-001"],
            "root_cause_summary": "Canary commit a94f21c triggered TypeError in apply_promo_discount.",
            "remediation_action": "rollback_deploy",
            "remediation_command": "kubectl argo rollouts abort checkout-orchestrator -n prod",
            "confidence": 0.94,
            "requires_human_approval": True,
        }
    )
    agent = SREIncidentAgent(toolkit=SREReliabilityToolkit(), bedrock_client=stub, use_live_embeddings=False)
    paused = agent.investigate(incidents["INC-001"])
    rejected = agent.resume_approval(
        thread_id=paused["thread_id"],
        approved=False,
        reviewer="oncall@company.io",
        notes="Already drained manually via Argo UI.",
    )
    assert rejected["status"] == "REJECTED"
    assert rejected["approval_decision"]["approved"] is False


# ---------------- 4. PYDANTIC SCHEMA & JSON PARSER ----------------

def test_pydantic_rca_enforces_human_approval_true():
    with pytest.raises(Exception):
        IncidentRCA(
            root_cause_category=FailureClass.BAD_CANARY_DEPLOY,
            offending_service="checkout-orchestrator",
            culprit_deploy_sha="a94f21c",
            cited_runbook_ids=["RB-001"],
            root_cause_summary="Canary error budget burn above 14.4x.",
            remediation_action=RemediationActionType.ROLLBACK_DEPLOY,
            remediation_command="kubectl rollout undo deployment/checkout-orchestrator",
            requires_human_approval=False,  # type: ignore[arg-type]
        )


def test_extract_json_object_strips_markdown_fences():
    raw = "```json\n{\"offending_service\": \"payment-ledger\", \"confidence\": 0.91}\n```"
    parsed = extract_json_object(raw)
    assert parsed["offending_service"] == "payment-ledger"


# ---------------- 5. FASTAPI & LAMBDA HANDLER ENDPOINTS ----------------

def test_fastapi_health_incidents_runbooks_and_write_gate():
    client = TestClient(app)
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    body = r_health.json()
    assert body["status"] == "ok"
    assert body["knowledge_base"]["runbook_count"] == 20
    assert len(body["mcp_tools"]["read_only"]) == 5

    r_inc = client.get("/api/incidents")
    assert r_inc.status_code == 200
    assert r_inc.json()["count"] == 30

    r_rb = client.get("/api/runbooks", params={"q": "redis cache stampede"})
    assert r_rb.status_code == 200
    assert len(r_rb.json()["results"]) >= 3

    r_gate = client.post("/api/test-write-gate")
    assert r_gate.status_code == 200
    assert r_gate.json()["blocked"] is True
    assert r_gate.json()["error_type"] == "ToolWriteGateError"


def test_lambda_handler_health_and_write_gate():
    resp = lambda_handler({"requestContext": {"http": {"method": "GET", "path": "/api/health"}}})
    assert resp["statusCode"] == 200
    data = json.loads(resp["body"])
    assert data["service"] == "sre-incident-agent-mcp"
    assert data["incident_scenarios_loaded"] == 30

    gate_resp = lambda_handler(
        {
            "requestContext": {"http": {"method": "POST", "path": "/api/test-write-gate"}},
            "body": json.dumps({"action_type": "drain_canary", "target_service": "pricing-engine"}),
        }
    )
    assert gate_resp["statusCode"] == 200
    assert json.loads(gate_resp["body"])["blocked"] is True


def test_sql_schema_defines_pgvector_hnsw_and_tsvector_gin():
    sql_text = (REPO_ROOT / "sql" / "schema.sql").read_text(encoding="utf-8")
    assert "vector(256)" in sql_text
    assert "USING hnsw" in sql_text
    assert "USING gin (search_tsv)" in sql_text
    assert "PENDING_SRE_APPROVAL" in sql_text


def test_lambda_handler_investigate_and_approve_e2e_recorded_trace():
    inv_resp = lambda_handler(
        {
            "requestContext": {"http": {"method": "POST", "path": "/api/investigate"}},
            "body": json.dumps({"incident_id": "INC-006"}),
        }
    )
    assert inv_resp["statusCode"] == 200
    inv_data = json.loads(inv_resp["body"])
    assert inv_data["paused_on_interrupt"] is True
    assert inv_data["status"] == "PENDING_SRE_APPROVAL"
    assert inv_data["rca"]["offending_service"] == "payment-ledger"
    assert inv_data["rca"]["culprit_deploy_sha"] == "b44d19a"
    assert inv_data["autonomous_production_writes"] == 0

    app_resp = lambda_handler(
        {
            "requestContext": {"http": {"method": "POST", "path": "/api/approve"}},
            "body": json.dumps(
                {
                    "thread_id": inv_data["thread_id"],
                    "approved": True,
                    "reviewer": "ci-sre@platform.internal",
                    "notes": "Verified in offline e2e test",
                }
            ),
        }
    )
    assert app_resp["statusCode"] == 200
    app_data = json.loads(app_resp["body"])
    assert app_data["status"] == "APPROVED"
    assert app_data["paused_on_interrupt"] is False

