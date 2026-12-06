"""FastAPI ASGI server for the Autonomous SRE Incident Investigation Agent."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from backend.app.agent import SREIncidentAgent
from backend.app.bedrock_client import (
    BedrockClient,
    CLAUDE_HAIKU_MODEL_ID,
    RecordedBedrockClient,
    TITAN_EMBED_MODEL_ID,
)
from backend.app.mcp_server import SREReliabilityToolkit, load_incidents_index
from backend.app.runbook_kb import RunbookKnowledgeBase
from backend.app.schemas import ApprovalRequest, InvestigateRequest, ToolWriteGateError

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCHMARK_PATH = REPO_ROOT / "benchmarks" / "results.json"
WEB_DIR = REPO_ROOT / "web"


def _build_runtime() -> tuple[RunbookKnowledgeBase, SREReliabilityToolkit, SREIncidentAgent]:
    use_live = os.getenv("USE_LIVE_BEDROCK", "0") == "1"
    client: BedrockClient = (
        BedrockClient() if use_live else RecordedBedrockClient(allow_live_fallback=True)
    )
    kb = RunbookKnowledgeBase(bedrock_client=client)
    toolkit = SREReliabilityToolkit(runbook_kb=kb)
    agent = SREIncidentAgent(
        toolkit=toolkit,
        bedrock_client=client,
        use_live_embeddings=use_live,
    )
    return kb, toolkit, agent


KB, TOOLKIT, AGENT = _build_runtime()
INCIDENTS_INDEX = load_incidents_index()

app = FastAPI(
    title="SRE Incident Investigation Agent (FastMCP + LangGraph)",
    version="1.0.0",
    description="Autonomous SRE Incident Investigation Agent with Domain Runbook KB, Read/Write-Isolated FastMCP, and LangGraph Human Approval Gate.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "sre-incident-agent-mcp",
        "version": "1.0.0",
        "runtime": "fastapi_asgi",
        "aws_region": os.getenv("AWS_REGION", "us-west-2"),
        "llm_model_id": CLAUDE_HAIKU_MODEL_ID,
        "embedding_model_id": TITAN_EMBED_MODEL_ID,
        "knowledge_base": KB.metadata(),
        "mcp_tools": {
            "read_only": [
                "get_service_topology",
                "query_service_metrics",
                "get_recent_deployments",
                "search_error_logs",
                "search_runbooks",
            ],
            "human_gated_write": ["propose_remediation"],
        },
        "incident_scenarios_loaded": len(INCIDENTS_INDEX),
    }


@app.get("/api/benchmark")
def get_benchmark() -> dict[str, Any]:
    if not BENCHMARK_PATH.exists():
        raise HTTPException(status_code=404, detail="Benchmark results.json not generated yet.")
    return json.loads(BENCHMARK_PATH.read_text(encoding="utf-8"))


@app.get("/api/incidents")
def list_incidents() -> dict[str, Any]:
    items = []
    for inc in INCIDENTS_INDEX.values():
        items.append(
            {
                "incident_id": inc["incident_id"],
                "failure_class": inc["failure_class"],
                "severity": inc["severity"],
                "alert_title": inc["alert_title"],
                "alerted_service": inc["alerted_service"],
                "alert_summary": inc["alert_summary"],
                "surface_error_log": inc["surface_error_log"],
            }
        )
    return {"count": len(items), "incidents": items}


@app.get("/api/runbooks")
def list_runbooks(q: str = "", service: str = "") -> dict[str, Any]:
    if q.strip():
        hits = KB.search(query=q, service=service or None, top_k=5)
        return {"query": q, "service": service, "results": [h.model_dump() for h in hits]}
    return {"count": len(KB.documents), "runbooks": KB.list_runbooks()}


@app.post("/api/investigate")
def investigate_incident(req: InvestigateRequest) -> dict[str, Any]:
    if req.incident_id and req.incident_id in INCIDENTS_INDEX:
        payload = dict(INCIDENTS_INDEX[req.incident_id])
    else:
        if not (req.alert_title or req.alert_summary):
            raise HTTPException(
                status_code=400,
                detail="Provide a known incident_id (INC-001..INC-030) or alert_title + alert_summary.",
            )
        svc = req.service or "checkout-orchestrator"
        payload = {
            "incident_id": req.incident_id or "INC-CUSTOM",
            "severity": req.severity,
            "alert_title": req.alert_title or f"{req.severity}: Anomaly on {svc}",
            "alerted_service": svc,
            "alert_summary": req.alert_summary or req.alert_title,
            "surface_error_log": req.error_log_snippet or f"ERROR [{svc}] elevated error rate detected",
            "telemetry_snapshot": {svc: {"http_5xx_pct": 14.5, "p99_ms": 2150}},
            "recent_deployments": [],
            "service_error_logs": {svc: [req.error_log_snippet or f"ERROR [{svc}] elevated error rate detected"]},
        }

    agent = AGENT
    if req.use_live_bedrock:
        live_client = BedrockClient()
        live_kb = RunbookKnowledgeBase(bedrock_client=live_client)
        agent = SREIncidentAgent(
            toolkit=SREReliabilityToolkit(runbook_kb=live_kb),
            bedrock_client=live_client,
            use_live_embeddings=True,
            checkpointer=AGENT.checkpointer,
        )

    return agent.investigate(payload)


@app.post("/api/approve")
def approve_remediation(req: ApprovalRequest) -> dict[str, Any]:
    try:
        return AGENT.resume_approval(
            thread_id=req.thread_id,
            approved=req.approved,
            reviewer=req.reviewer,
            notes=req.notes,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not resume thread '{req.thread_id}': {exc}") from exc


@app.post("/api/test-write-gate")
def test_write_gate(action_type: str = "rollback_deploy", target_service: str = "checkout-orchestrator") -> dict[str, Any]:
    """Demonstrates that direct autonomous production writes are blocked by ToolWriteGateError."""
    try:
        TOOLKIT.execute_production_write(action_type=action_type, target_service=target_service)
    except ToolWriteGateError as exc:
        return {
            "blocked": True,
            "error_type": "ToolWriteGateError",
            "message": str(exc),
        }
    return {"blocked": False}


@app.get("/")
def serve_index() -> Any:
    index_file = WEB_DIR / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return {"message": "SRE Incident Investigation Agent API running. Visit /docs for OpenAPI."}


@app.get("/{asset_name}")
def serve_web_asset(asset_name: str) -> Any:
    allowed = {"architecture.svg", "architecture.excalidraw", "sequence_diagram.svg", "sequence_diagram.excalidraw"}
    if asset_name in allowed and (WEB_DIR / asset_name).exists():
        return FileResponse(WEB_DIR / asset_name)
    raise HTTPException(status_code=404, detail="Not found")
