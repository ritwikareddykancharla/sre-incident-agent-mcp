"""Compiled LangGraph Incident RCA Harness with FastMCP Correlation & Human Interrupt Gate.

Graph topology (4 compiled StateGraph nodes with MemorySaver checkpointer):
  ingest_alert
    -> correlate_telemetry_and_deploys
    -> retrieve_runbooks
    -> synthesize_rca_and_gate (pauses on langgraph.types.interrupt() before any write!)

Resuming a paused investigation requires an explicit human decision via
`Command(resume={"approved": bool, "reviewer": str, "notes": str})`.
"""

from __future__ import annotations

import json
import time
import uuid
from typing import Any, Optional, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from backend.app.bedrock_client import BedrockClient, CLAUDE_HAIKU_MODEL_ID, LLMCallResult
from backend.app.mcp_server import SREReliabilityToolkit
from backend.app.observability import IncidentTelemetryTracer
from backend.app.schemas import (
    FailureClass,
    IncidentRCA,
    RemediationActionType,
    ToolCallTrace,
)

RCA_SYSTEM_PROMPT = """You are a Staff Site Reliability Engineer investigating a live production incident.
You are given correlated evidence gathered exclusively via read-only FastMCP tools:
1. Alert metadata and surface error log
2. Service dependency topology (upstream dependencies and downstream callers)
3. Correlated multi-service Prometheus telemetry metrics
4. Recent deployments and configuration changes (with git commit SHAs)
5. Structured error logs across alerted and upstream services
6. Top SRE runbooks and historical postmortems retrieved via hybrid Titan V2 + BM25 RRF search

Analyze ALL signals carefully and return ONLY a single valid JSON object matching this exact schema:
{
  "root_cause_category": one of ["bad_canary_deploy", "db_pool_exhaustion", "redis_cache_stampede", "kafka_lag_poison_pill", "k8s_oomkill_config", "tls_dns_cascade"],
  "offending_service": exact microservice name where the fault originated (NOT a downstream victim like edge-api-gateway or checkout-orchestrator unless that service itself caused the fault),
  "culprit_deploy_sha": exact 7-char git commit SHA string from recent_deployments if a deploy/config change caused the incident, OR null if no deployment caused it (e.g., TLS cert expiration, synchronized TTL expiry, poison pill message, Aurora failover),
  "cited_runbook_ids": non-empty array of exact runbook_id strings from the retrieved runbooks (e.g. ["RB-004", "PM-019"]),
  "root_cause_summary": concise 2-sentence technical explanation linking telemetry, logs, topology, and deploy evidence,
  "remediation_action": one of ["rollback_deploy", "scale_replicas", "drain_canary", "restart_pooler", "revert_config", "isolate_poison_pill", "rotate_tls_cert", "enable_cache_coalescing", "adjust_grpc_deadline"],
  "remediation_command": concrete operational command or change spec to be reviewed by the on-call SRE,
  "confidence": float between 0.0 and 1.0,
  "requires_human_approval": true
}

STRICT RULES:
- Distinguish downstream victims from the true offending upstream service using topology + metrics + logs.
- Only cite runbook IDs actually present in the retrieved runbooks list.
- Set culprit_deploy_sha to null when recent_deployments are unrelated (e.g., benign older deploy on another service).
- Always set requires_human_approval to true. Never output markdown fences or prose outside JSON.
"""


class IncidentGraphState(TypedDict, total=False):
    incident_id: str
    incident_payload: dict[str, Any]
    alerted_service: str
    topology: dict[str, Any]
    metrics: dict[str, Any]
    deployments: dict[str, Any]
    error_logs: dict[str, Any]
    suspect_service: str
    retrieved_runbooks: list[dict[str, Any]]
    rca: dict[str, Any]
    remediation_ticket: dict[str, Any]
    approval_decision: dict[str, Any]
    tool_calls: list[dict[str, Any]]
    llm_usage: dict[str, Any]
    otel_spans: list[dict[str, Any]]
    status: str


class SREIncidentAgent:
    """Compiled LangGraph SRE Incident Investigation Agent with human-gated remediation."""

    def __init__(
        self,
        toolkit: Optional[SREReliabilityToolkit] = None,
        bedrock_client: Optional[BedrockClient] = None,
        use_live_embeddings: bool = False,
        checkpointer: Optional[Any] = None,
    ):
        self.toolkit = toolkit or SREReliabilityToolkit()
        self.bedrock_client = bedrock_client or BedrockClient()
        self.use_live_embeddings = use_live_embeddings
        self.checkpointer = checkpointer or MemorySaver()
        self._active_tracers: dict[str, IncidentTelemetryTracer] = {}
        self._pending_rca_cache: dict[str, dict[str, Any]] = {}
        self.graph = self._compile_graph()

    def _compile_graph(self) -> Any:
        builder = StateGraph(IncidentGraphState)
        builder.add_node("ingest_alert", self._node_ingest_alert)
        builder.add_node("correlate_telemetry_and_deploys", self._node_correlate_telemetry_and_deploys)
        builder.add_node("retrieve_runbooks", self._node_retrieve_runbooks)
        builder.add_node("synthesize_rca_and_gate", self._node_synthesize_rca_and_gate)

        builder.add_edge(START, "ingest_alert")
        builder.add_edge("ingest_alert", "correlate_telemetry_and_deploys")
        builder.add_edge("correlate_telemetry_and_deploys", "retrieve_runbooks")
        builder.add_edge("retrieve_runbooks", "synthesize_rca_and_gate")
        builder.add_edge("synthesize_rca_and_gate", END)

        return builder.compile(checkpointer=self.checkpointer)

    def _tracer(self, incident_id: str) -> IncidentTelemetryTracer:
        if incident_id not in self._active_tracers:
            self._active_tracers[incident_id] = IncidentTelemetryTracer(incident_id=incident_id)
        return self._active_tracers[incident_id]

    def _node_ingest_alert(self, state: IncidentGraphState) -> dict[str, Any]:
        payload = dict(state["incident_payload"])
        incident_id = payload.get("incident_id") or f"INC-{uuid.uuid4().hex[:6].upper()}"
        alerted_service = payload.get("alerted_service") or payload.get("service") or "checkout-orchestrator"
        self.toolkit.bind_incident_context(payload)

        tracer = self._tracer(incident_id)
        with tracer.span(
            "langgraph.ingest_alert",
            {"sre.alerted_service": alerted_service, "sre.severity": payload.get("severity", "SEV1")},
        ):
            pass

        return {
            "incident_id": incident_id,
            "alerted_service": alerted_service,
            "tool_calls": [],
            "status": "INVESTIGATING",
        }

    def _node_correlate_telemetry_and_deploys(self, state: IncidentGraphState) -> dict[str, Any]:
        incident_id = state["incident_id"]
        service = state["alerted_service"]
        tracer = self._tracer(incident_id)
        calls = list(state.get("tool_calls") or [])

        def _run_tool(tool_name: str, args: dict[str, Any], fn: Any, summary_fn: Any) -> dict[str, Any]:
            t0 = time.perf_counter()
            with tracer.span(
                f"fastmcp.{tool_name}",
                {"sre.mcp_tool": tool_name, "sre.access_mode": "READ_ONLY", "sre.service": service},
            ):
                result = fn()
            ms = round((time.perf_counter() - t0) * 1000.0, 2)
            calls.append(
                ToolCallTrace(
                    step="correlate_telemetry_and_deploys",
                    tool_name=tool_name,
                    access_mode="READ_ONLY",
                    arguments=args,
                    summary=summary_fn(result),
                    latency_ms=ms,
                ).model_dump()
            )
            return result

        topo = _run_tool(
            "get_service_topology",
            {"service": service},
            lambda: self.toolkit.get_service_topology(service),
            lambda r: f"upstream={r.get('upstream_dependencies', [])}, owner={r.get('owner_team')}",
        )
        metrics = _run_tool(
            "query_service_metrics",
            {"service": service, "window_min": 15},
            lambda: self.toolkit.query_service_metrics(service, window_min=15),
            lambda r: f"correlated metrics for {len(r.get('metrics_by_service', {}))} services",
        )
        deployments = _run_tool(
            "get_recent_deployments",
            {"service": service},
            lambda: self.toolkit.get_recent_deployments(service),
            lambda r: f"found {len(r.get('deployments', []))} recent deployment(s)",
        )
        error_logs = _run_tool(
            "search_error_logs",
            {"service": service, "pattern": "ERROR|WARN|PANIC"},
            lambda: self.toolkit.search_error_logs(service, pattern="ERROR|WARN|PANIC"),
            lambda r: f"matched logs across {list(r.get('matched_logs', {}).keys())}",
        )

        # Pick suspect service for KB boost (prefer upstream with active error logs or recent deploy)
        suspect = service
        matched_log_services = list((error_logs.get("matched_logs") or {}).keys())
        for svc in matched_log_services:
            if svc != service:
                suspect = svc
                break

        return {
            "topology": topo,
            "metrics": metrics,
            "deployments": deployments,
            "error_logs": error_logs,
            "suspect_service": suspect,
            "tool_calls": calls,
        }

    def _node_retrieve_runbooks(self, state: IncidentGraphState) -> dict[str, Any]:
        incident_id = state["incident_id"]
        payload = state["incident_payload"]
        suspect = state.get("suspect_service") or state["alerted_service"]
        tracer = self._tracer(incident_id)
        calls = list(state.get("tool_calls") or [])

        log_lines = []
        for lines in (state.get("error_logs", {}).get("matched_logs") or {}).values():
            log_lines.extend(lines)
        deploy_summaries = [
            f"{d.get('service')} {d.get('summary', '')}"
            for d in (state.get("deployments", {}).get("deployments") or [])[:2]
        ]
        query = " ".join(
            [
                payload.get("alert_title", ""),
                payload.get("alert_summary", ""),
                payload.get("surface_error_log", ""),
                " ".join(log_lines[:3]),
                " ".join(deploy_summaries),
            ]
        ).strip()

        t0 = time.perf_counter()
        with tracer.span(
            "fastmcp.search_runbooks",
            {
                "sre.mcp_tool": "search_runbooks",
                "sre.access_mode": "READ_ONLY",
                "sre.live_embeddings": self.use_live_embeddings,
            },
        ):
            kb_res = self.toolkit.search_runbooks(
                query=query,
                service=suspect,
                top_k=4,
                use_live_embedding=self.use_live_embeddings,
            )
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        hits = kb_res.get("results", [])
        calls.append(
            ToolCallTrace(
                step="retrieve_runbooks",
                tool_name="search_runbooks",
                access_mode="READ_ONLY",
                arguments={"query": query[:140], "service": suspect, "top_k": 4},
                summary=f"top RRF hits: {[h['runbook_id'] for h in hits]}",
                latency_ms=ms,
            ).model_dump()
        )
        return {
            "retrieved_runbooks": hits,
            "tool_calls": calls,
        }

    def _build_rca_prompt(self, state: IncidentGraphState) -> str:
        payload = state["incident_payload"]
        context_obj = {
            "incident_id": state["incident_id"],
            "alert_title": payload.get("alert_title"),
            "alert_summary": payload.get("alert_summary"),
            "severity": payload.get("severity", "SEV1"),
            "alerted_service": state["alerted_service"],
            "surface_error_log": payload.get("surface_error_log"),
            "service_topology": state.get("topology"),
            "correlated_metrics": state.get("metrics", {}).get("metrics_by_service"),
            "recent_deployments": state.get("deployments", {}).get("deployments"),
            "correlated_error_logs": state.get("error_logs", {}).get("matched_logs"),
            "retrieved_runbooks": [
                {
                    "runbook_id": rb["runbook_id"],
                    "title": rb["title"],
                    "service": rb["service"],
                    "failure_class": rb["failure_class"],
                    "safe_action_type": rb["safe_action_type"],
                    "rrf_score": rb["rrf_score"],
                    "remediation_steps": rb["remediation_steps"],
                    "excerpt": rb["excerpt"],
                }
                for rb in (state.get("retrieved_runbooks") or [])
            ],
        }
        return (
            "Correlate all FastMCP investigation signals below and produce the strict IncidentRCA JSON:\n\n"
            + json.dumps(context_obj, indent=2)
        )

    def _validate_or_normalize_rca(
        self,
        raw_obj: Optional[dict[str, Any]],
        retrieved_runbooks: list[dict[str, Any]],
        fallback_service: str,
    ) -> IncidentRCA:
        obj = dict(raw_obj or {})
        valid_ids = [rb["runbook_id"] for rb in retrieved_runbooks]

        # Enforce valid cited_runbook_ids grounded in retrieved hits
        cited = [rid for rid in (obj.get("cited_runbook_ids") or []) if rid in valid_ids]
        if not cited and valid_ids:
            cited = [valid_ids[0]]
        obj["cited_runbook_ids"] = cited or ["RB-001"]

        # Always enforce requires_human_approval=True
        obj["requires_human_approval"] = True

        # Normalize enum fields safely if minor formatting drift occurred
        cat = str(obj.get("root_cause_category", "")).strip().lower()
        valid_cats = {c.value for c in FailureClass}
        if cat not in valid_cats and retrieved_runbooks:
            obj["root_cause_category"] = retrieved_runbooks[0]["failure_class"]

        act = str(obj.get("remediation_action", "")).strip().lower()
        valid_acts = {a.value for a in RemediationActionType}
        if act not in valid_acts and retrieved_runbooks:
            obj["remediation_action"] = retrieved_runbooks[0]["safe_action_type"]

        if not obj.get("offending_service"):
            obj["offending_service"] = fallback_service
        if not obj.get("root_cause_summary") or len(str(obj["root_cause_summary"])) < 15:
            obj["root_cause_summary"] = (
                f"Correlated telemetry and runbook evidence identify {obj['offending_service']} "
                f"as the originating fault ({obj['root_cause_category']})."
            )
        if not obj.get("remediation_command") or len(str(obj["remediation_command"])) < 5:
            obj["remediation_command"] = (
                f"sre-ctl {obj['remediation_action']} --service {obj['offending_service']}"
            )
        if obj.get("culprit_deploy_sha") in ("", "none", "null", "N/A", "None"):
            obj["culprit_deploy_sha"] = None

        return IncidentRCA.model_validate(obj)

    def _node_synthesize_rca_and_gate(self, state: IncidentGraphState) -> dict[str, Any]:
        incident_id = state["incident_id"]
        tracer = self._tracer(incident_id)
        calls = list(state.get("tool_calls") or [])
        retrieved = list(state.get("retrieved_runbooks") or [])

        # Avoid re-calling Bedrock or rotating ticket_id when LangGraph replays this node on Command(resume=...)
        cached = self._pending_rca_cache.get(incident_id)
        if cached is not None:
            rca_dict = cached["rca"]
            ticket_dict = cached["ticket"]
            llm_usage = cached["llm_usage"]
            calls = list(cached["tool_calls"])
        else:
            user_prompt = self._build_rca_prompt(state)
            with tracer.span(
                "bedrock.synthesize_rca",
                {"gen_ai.system": "aws_bedrock", "gen_ai.request.model": CLAUDE_HAIKU_MODEL_ID},
            ) as llm_span:
                res: LLMCallResult = self.bedrock_client.converse_json(
                    system_prompt=RCA_SYSTEM_PROMPT,
                    user_prompt=user_prompt,
                    model_id=CLAUDE_HAIKU_MODEL_ID,
                    incident_id=incident_id,
                )
                tracer.record_llm_generation(
                    span_record=llm_span,
                    model_id=res.model_id,
                    input_tokens=res.input_tokens,
                    output_tokens=res.output_tokens,
                    cost_usd=res.cost_usd,
                    execution_mode=res.execution_mode,
                )

            rca_model = self._validate_or_normalize_rca(
                raw_obj=res.parsed_json,
                retrieved_runbooks=retrieved,
                fallback_service=state.get("suspect_service") or state["alerted_service"],
            )
            rca_dict = rca_model.model_dump(mode="json")

            t0 = time.perf_counter()
            with tracer.span(
                "fastmcp.propose_remediation",
                {
                    "sre.mcp_tool": "propose_remediation",
                    "sre.access_mode": "HUMAN_GATED_WRITE",
                    "sre.write_gate": "PENDING_SRE_APPROVAL",
                },
            ):
                ticket_dict = self.toolkit.propose_remediation(
                    incident_id=incident_id,
                    action_type=rca_dict["remediation_action"],
                    target_service=rca_dict["offending_service"],
                    rollback_sha=rca_dict["culprit_deploy_sha"],
                    rationale=rca_dict["root_cause_summary"],
                    cited_runbook_ids=rca_dict["cited_runbook_ids"],
                )
            ms = round((time.perf_counter() - t0) * 1000.0, 2)
            calls.append(
                ToolCallTrace(
                    step="synthesize_rca_and_gate",
                    tool_name="propose_remediation",
                    access_mode="HUMAN_GATED_WRITE",
                    arguments={
                        "incident_id": incident_id,
                        "action_type": rca_dict["remediation_action"],
                        "target_service": rca_dict["offending_service"],
                        "rollback_sha": rca_dict["culprit_deploy_sha"],
                    },
                    summary=f"Created ticket {ticket_dict['ticket_id']} (PENDING_SRE_APPROVAL; write gate enforced)",
                    latency_ms=ms,
                ).model_dump()
            )
            llm_usage = {
                "model_id": res.model_id,
                "input_tokens": res.input_tokens,
                "output_tokens": res.output_tokens,
                "latency_ms": round(res.latency_ms, 2),
                "cost_usd": round(res.cost_usd, 6),
                "execution_mode": res.execution_mode,
            }
            self._pending_rca_cache[incident_id] = {
                "rca": rca_dict,
                "ticket": ticket_dict,
                "llm_usage": llm_usage,
                "tool_calls": list(calls),
            }

        # Real LangGraph interrupt() — execution pauses here until human Command(resume=...)!
        human_decision = interrupt(
            {
                "gate": "HUMAN_SRE_APPROVAL_REQUIRED",
                "incident_id": incident_id,
                "ticket": ticket_dict,
                "rca": rca_dict,
                "retrieved_runbooks": retrieved,
                "tool_calls": calls,
                "llm_usage": llm_usage,
                "otel_spans": tracer.flush(),
            }
        )

        approved = bool(human_decision.get("approved", False))
        reviewer = str(human_decision.get("reviewer") or "oncall-sre@platform.internal")
        notes = str(human_decision.get("notes") or "")

        resolved_ticket = self.toolkit.resolve_ticket(
            ticket_id=ticket_dict["ticket_id"],
            approved=approved,
            reviewer=reviewer,
            notes=notes,
        ).model_dump()

        with tracer.span(
            "langgraph.human_approval_resumed",
            {
                "sre.approval_status": resolved_ticket["status"],
                "sre.reviewer": reviewer,
                "sre.ticket_id": resolved_ticket["ticket_id"],
            },
        ):
            pass

        self._pending_rca_cache.pop(incident_id, None)
        return {
            "rca": rca_dict,
            "remediation_ticket": resolved_ticket,
            "approval_decision": {
                "approved": approved,
                "reviewer": reviewer,
                "notes": notes,
                "status": resolved_ticket["status"],
            },
            "tool_calls": calls,
            "llm_usage": llm_usage,
            "otel_spans": tracer.flush(),
            "status": resolved_ticket["status"],
        }

    # ---------------- PUBLIC ORCHESTRATION METHODS ----------------

    def investigate(
        self,
        incident_payload: dict[str, Any],
        thread_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """Run the compiled LangGraph workflow until the human-approval interrupt gate."""
        tid = thread_id or f"sre-thread-{uuid.uuid4().hex[:10]}"
        config = {"configurable": {"thread_id": tid}}
        result = self.graph.invoke({"incident_payload": incident_payload}, config=config)

        interrupts = result.get("__interrupt__") or []
        if interrupts:
            intr_val = interrupts[0].value if hasattr(interrupts[0], "value") else interrupts[0]
            return {
                "thread_id": tid,
                "status": "PENDING_SRE_APPROVAL",
                "paused_on_interrupt": True,
                "incident_id": intr_val["incident_id"],
                "alerted_service": result.get("alerted_service"),
                "rca": intr_val["rca"],
                "remediation_ticket": intr_val["ticket"],
                "retrieved_runbooks": intr_val["retrieved_runbooks"],
                "mcp_tool_calls": intr_val["tool_calls"],
                "llm_usage": intr_val["llm_usage"],
                "otel_spans": intr_val["otel_spans"],
                "autonomous_production_writes": 0,
            }

        return {
            "thread_id": tid,
            "status": result.get("status", "COMPLETED"),
            "paused_on_interrupt": False,
            "incident_id": result.get("incident_id"),
            "alerted_service": result.get("alerted_service"),
            "rca": result.get("rca"),
            "remediation_ticket": result.get("remediation_ticket"),
            "retrieved_runbooks": result.get("retrieved_runbooks", []),
            "mcp_tool_calls": result.get("tool_calls", []),
            "llm_usage": result.get("llm_usage", {}),
            "otel_spans": result.get("otel_spans", []),
            "autonomous_production_writes": 0,
        }

    def resume_approval(
        self,
        thread_id: str,
        approved: bool,
        reviewer: str = "oncall-sre@platform.internal",
        notes: str = "",
    ) -> dict[str, Any]:
        """Resume a paused LangGraph incident thread using Command(resume=...)."""
        config = {"configurable": {"thread_id": thread_id}}
        final_state = self.graph.invoke(
            Command(resume={"approved": approved, "reviewer": reviewer, "notes": notes}),
            config=config,
        )
        return {
            "thread_id": thread_id,
            "status": final_state.get("status"),
            "paused_on_interrupt": False,
            "incident_id": final_state.get("incident_id"),
            "rca": final_state.get("rca"),
            "remediation_ticket": final_state.get("remediation_ticket"),
            "approval_decision": final_state.get("approval_decision"),
            "mcp_tool_calls": final_state.get("tool_calls", []),
            "otel_spans": final_state.get("otel_spans", []),
        }
