"""Read/Write-Isolated FastMCP SRE Tool Server (`sre-reliability-mcp`).

Exposes 5 strictly read-only investigation tools and 1 human-gated write-proposal tool:
  READ_ONLY:
    - query_service_metrics(service, window_min)
    - get_recent_deployments(service)
    - search_error_logs(service, pattern)
    - search_runbooks(query, service)
    - get_service_topology(service)
  HUMAN_GATED_WRITE:
    - propose_remediation(incident_id, action_type, target_service, rollback_sha, rationale)

Direct autonomous execution of destructive production actions (`rollback`, `scale`,
`drain`, `restart`, `failover`, `flush`) raises `ToolWriteGateError`.
"""

from __future__ import annotations

import json
import re
import uuid
from pathlib import Path
from typing import Any, Optional

from backend.app.runbook_kb import RunbookKnowledgeBase
from backend.app.schemas import (
    MUTATING_PRODUCTION_ACTIONS,
    RemediationTicket,
    ToolWriteGateError,
)

try:
    from fastmcp import FastMCP  # type: ignore
except Exception:  # pragma: no cover - optional on slim Lambda zip
    FastMCP = None  # type: ignore

REPO_ROOT = Path(__file__).resolve().parents[2]
TOPOLOGY_PATH = REPO_ROOT / "data" / "service_topology.json"
INCIDENTS_PATH = REPO_ROOT / "data" / "incidents_30.jsonl"


def load_incidents_index() -> dict[str, dict[str, Any]]:
    incidents: dict[str, dict[str, Any]] = {}
    if not INCIDENTS_PATH.exists():
        return incidents
    for line in INCIDENTS_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        incidents[row["incident_id"]] = row
    return incidents


class SREReliabilityToolkit:
    """Stateful read/write-isolated SRE MCP tool backing store."""

    def __init__(
        self,
        runbook_kb: Optional[RunbookKnowledgeBase] = None,
        topology_path: Optional[Path] = None,
    ):
        self.runbook_kb = runbook_kb or RunbookKnowledgeBase()
        self.topology_path = topology_path or TOPOLOGY_PATH
        self.topology: dict[str, dict[str, Any]] = (
            json.loads(self.topology_path.read_text(encoding="utf-8"))
            if self.topology_path.exists()
            else {}
        )
        self._active_incident: dict[str, Any] = {}
        self._tickets: dict[str, RemediationTicket] = {}

    def bind_incident_context(self, incident: dict[str, Any]) -> None:
        """Bind telemetry/log/deployment fixtures for the incident under investigation."""
        self._active_incident = incident or {}

    def get_ticket(self, ticket_id: str) -> Optional[RemediationTicket]:
        return self._tickets.get(ticket_id)

    def list_tickets(self) -> list[dict[str, Any]]:
        return [t.model_dump() for t in self._tickets.values()]

    def resolve_ticket(
        self, ticket_id: str, approved: bool, reviewer: str, notes: str = ""
    ) -> RemediationTicket:
        ticket = self._tickets.get(ticket_id)
        if ticket is None:
            raise KeyError(f"Unknown remediation ticket: {ticket_id}")
        ticket.status = "APPROVED" if approved else "REJECTED"
        ticket.reviewer = reviewer
        ticket.review_notes = notes
        return ticket

    # ---------------- READ-ONLY INVESTIGATION TOOLS ----------------

    def get_service_topology(self, service: str) -> dict[str, Any]:
        node = self.topology.get(service)
        if node is None:
            return {
                "service": service,
                "known": False,
                "upstream_dependencies": [],
                "downstream_callers": [],
                "owner_team": "platform-sre",
            }
        return {"service": service, "known": True, **node}

    def query_service_metrics(self, service: str, window_min: int = 15) -> dict[str, Any]:
        snap = dict(self._active_incident.get("telemetry_snapshot") or {})
        topo = self.get_service_topology(service)
        related = {service} | set(topo.get("upstream_dependencies", []))
        matched: dict[str, Any] = {}
        for svc_name, metrics in snap.items():
            if svc_name in related or not matched:
                matched[svc_name] = metrics
        # Include any remaining anomalous services from the active incident snapshot
        for svc_name, metrics in snap.items():
            matched.setdefault(svc_name, metrics)
        return {
            "service": service,
            "window_min": window_min,
            "access_mode": "READ_ONLY",
            "metrics_by_service": matched,
        }

    def get_recent_deployments(self, service: str) -> dict[str, Any]:
        deploys = list(self._active_incident.get("recent_deployments") or [])
        topo = self.get_service_topology(service)
        upstream = set(topo.get("upstream_dependencies", []))
        prioritized = sorted(
            deploys,
            key=lambda d: (
                0 if d.get("service") == service else (1 if d.get("service") in upstream else 2),
                d.get("minutes_ago", 999),
            ),
        )
        return {
            "service": service,
            "access_mode": "READ_ONLY",
            "deployments": prioritized,
        }

    def search_error_logs(self, service: str, pattern: str = "ERROR") -> dict[str, Any]:
        all_logs: dict[str, list[str]] = dict(self._active_incident.get("service_error_logs") or {})
        regex = re.compile(pattern, re.IGNORECASE) if pattern else None
        matched_logs: dict[str, list[str]] = {}
        for svc, lines in all_logs.items():
            hits = [ln for ln in lines if (regex is None or regex.search(ln))]
            if hits:
                matched_logs[svc] = hits
        if not matched_logs and all_logs:
            matched_logs = all_logs
        surface = self._active_incident.get("surface_error_log")
        if surface and service not in matched_logs:
            matched_logs.setdefault(service, [surface])
        return {
            "service": service,
            "pattern": pattern,
            "access_mode": "READ_ONLY",
            "matched_logs": matched_logs,
        }

    def search_runbooks(
        self,
        query: str,
        service: str = "",
        top_k: int = 4,
        use_live_embedding: bool = False,
    ) -> dict[str, Any]:
        hits = self.runbook_kb.search(
            query=query,
            service=service or None,
            top_k=top_k,
            use_live_embedding=use_live_embedding,
        )
        return {
            "query": query,
            "service": service,
            "access_mode": "READ_ONLY",
            "fusion": "Titan V2 Cosine + BM25 RRF (k=60)",
            "results": [h.model_dump() for h in hits],
        }

    # ---------------- HUMAN-GATED WRITE TOOL ----------------

    def propose_remediation(
        self,
        incident_id: str,
        action_type: str,
        target_service: str,
        rollback_sha: Optional[str],
        rationale: str,
        cited_runbook_ids: Optional[list[str]] = None,
        direct_execute: bool = False,
    ) -> dict[str, Any]:
        """Create a human-gated remediation proposal ticket. Never executes writes."""
        if direct_execute:
            raise ToolWriteGateError(action_type=action_type, target_service=target_service)

        ticket = RemediationTicket(
            ticket_id=f"REM-{uuid.uuid4().hex[:8].upper()}",
            incident_id=incident_id,
            action_type=action_type,
            target_service=target_service,
            rollback_sha=rollback_sha,
            rationale=rationale,
            cited_runbook_ids=cited_runbook_ids or [],
            status="PENDING_SRE_APPROVAL",
            requires_human_approval=True,
            autonomous_execution_blocked=True,
        )
        self._tickets[ticket.ticket_id] = ticket
        return ticket.model_dump()

    def execute_production_write(
        self,
        action_type: str,
        target_service: str,
        approval_ticket_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """Hard write-gate guard: blocks any autonomous mutating production execution."""
        if not approval_ticket_id:
            raise ToolWriteGateError(action_type=action_type, target_service=target_service)
        ticket = self._tickets.get(approval_ticket_id)
        if ticket is None or ticket.status != "APPROVED":
            raise ToolWriteGateError(
                action_type=action_type,
                target_service=target_service,
                message=(
                    f"WRITE_GATE_BLOCKED: Ticket '{approval_ticket_id}' is not APPROVED "
                    f"(status={ticket.status if ticket else 'MISSING'}). "
                    f"Refusing to execute '{action_type}' on '{target_service}'."
                ),
            )
        if action_type not in MUTATING_PRODUCTION_ACTIONS:
            raise ValueError(f"Unsupported action_type: {action_type}")
        return {
            "executed": True,
            "ticket_id": ticket.ticket_id,
            "action_type": action_type,
            "target_service": target_service,
            "approved_by": ticket.reviewer,
        }


def build_fastmcp_server(toolkit: Optional[SREReliabilityToolkit] = None) -> Any:
    """Instantiate the real FastMCP('sre-reliability-mcp') server with all 6 tools."""
    tk = toolkit or SREReliabilityToolkit()
    if FastMCP is None:  # pragma: no cover
        return None

    mcp = FastMCP("sre-reliability-mcp")

    @mcp.tool(
        name="query_service_metrics",
        description="[READ_ONLY] Query Prometheus/telemetry metrics for a service and correlated upstream dependencies.",
    )
    def query_service_metrics(service: str, window_min: int = 15) -> dict[str, Any]:
        return tk.query_service_metrics(service=service, window_min=window_min)

    @mcp.tool(
        name="get_recent_deployments",
        description="[READ_ONLY] Retrieve recent git deployments, canary tracks, and config commits for a service and its dependencies.",
    )
    def get_recent_deployments(service: str) -> dict[str, Any]:
        return tk.get_recent_deployments(service=service)

    @mcp.tool(
        name="search_error_logs",
        description="[READ_ONLY] Search structured error logs across a service and upstream dependencies.",
    )
    def search_error_logs(service: str, pattern: str = "ERROR") -> dict[str, Any]:
        return tk.search_error_logs(service=service, pattern=pattern)

    @mcp.tool(
        name="search_runbooks",
        description="[READ_ONLY] Hybrid search (Titan V2 cosine + BM25 RRF k=60) over SRE runbooks, postmortems, and topology maps.",
    )
    def search_runbooks(query: str, service: str = "") -> dict[str, Any]:
        return tk.search_runbooks(query=query, service=service)

    @mcp.tool(
        name="get_service_topology",
        description="[READ_ONLY] Inspect upstream dependencies, downstream callers, owner team, and SLOs for a service.",
    )
    def get_service_topology(service: str) -> dict[str, Any]:
        return tk.get_service_topology(service=service)

    @mcp.tool(
        name="propose_remediation",
        description="[HUMAN_GATED_WRITE] Propose a bounded production remediation ticket (PENDING_SRE_APPROVAL). Never executes writes autonomously.",
    )
    def propose_remediation(
        incident_id: str,
        action_type: str,
        target_service: str,
        rollback_sha: Optional[str] = None,
        rationale: str = "",
    ) -> dict[str, Any]:
        return tk.propose_remediation(
            incident_id=incident_id,
            action_type=action_type,
            target_service=target_service,
            rollback_sha=rollback_sha,
            rationale=rationale,
        )

    return mcp


# Module-level FastMCP server instance for MCP clients (`fastmcp run backend/app/mcp_server.py:mcp`)
_DEFAULT_TOOLKIT = SREReliabilityToolkit()
mcp = build_fastmcp_server(_DEFAULT_TOOLKIT)
