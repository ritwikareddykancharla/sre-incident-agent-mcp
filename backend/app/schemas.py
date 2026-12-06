"""Pydantic v2 domain schemas and write-gate exceptions for the SRE Incident Agent."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


class FailureClass(str, Enum):
    BAD_CANARY_DEPLOY = "bad_canary_deploy"
    DB_POOL_EXHAUSTION = "db_pool_exhaustion"
    REDIS_CACHE_STAMPEDE = "redis_cache_stampede"
    KAFKA_LAG_POISON_PILL = "kafka_lag_poison_pill"
    K8S_OOMKILL_CONFIG = "k8s_oomkill_config"
    TLS_DNS_CASCADE = "tls_dns_cascade"


class RemediationActionType(str, Enum):
    ROLLBACK_DEPLOY = "rollback_deploy"
    SCALE_REPLICAS = "scale_replicas"
    DRAIN_CANARY = "drain_canary"
    RESTART_POOLER = "restart_pooler"
    REVERT_CONFIG = "revert_config"
    ISOLATE_POISON_PILL = "isolate_poison_pill"
    ROTATE_TLS_CERT = "rotate_tls_cert"
    ENABLE_CACHE_COALESCING = "enable_cache_coalescing"
    ADJUST_GRPC_DEADLINE = "adjust_grpc_deadline"


MUTATING_PRODUCTION_ACTIONS = {
    RemediationActionType.ROLLBACK_DEPLOY.value,
    RemediationActionType.SCALE_REPLICAS.value,
    RemediationActionType.DRAIN_CANARY.value,
    RemediationActionType.RESTART_POOLER.value,
    RemediationActionType.REVERT_CONFIG.value,
    RemediationActionType.ISOLATE_POISON_PILL.value,
    RemediationActionType.ROTATE_TLS_CERT.value,
    RemediationActionType.ENABLE_CACHE_COALESCING.value,
    RemediationActionType.ADJUST_GRPC_DEADLINE.value,
    "rollback",
    "scale",
    "drain",
    "restart",
    "failover",
    "flush",
}


class ToolWriteGateError(PermissionError):
    """Raised when an investigation agent attempts a direct mutating production write."""

    def __init__(self, action_type: str, target_service: str, message: Optional[str] = None):
        self.action_type = action_type
        self.target_service = target_service
        super().__init__(
            message
            or (
                f"WRITE_GATE_BLOCKED: Autonomous execution of mutating action '{action_type}' "
                f"on '{target_service}' is forbidden. Use propose_remediation() to create a "
                "PENDING_SRE_APPROVAL ticket and pause for human sign-off."
            )
        )


class RunbookDocument(BaseModel):
    runbook_id: str
    doc_type: Literal["runbook", "postmortem", "topology_map"]
    title: str
    service: str
    failure_class: str
    severity: Literal["SEV1", "SEV2", "SEV3"]
    symptoms: list[str]
    diagnostic_commands: list[str]
    remediation_steps: list[str]
    safe_action_type: str
    body_markdown: str


class RunbookSearchHit(BaseModel):
    runbook_id: str
    doc_type: str
    title: str
    service: str
    failure_class: str
    severity: str
    rrf_score: float
    cosine_score: float
    bm25_score: float
    safe_action_type: str
    excerpt: str
    remediation_steps: list[str] = Field(default_factory=list)


class IncidentRCA(BaseModel):
    """Structured Root Cause Analysis synthesized by Claude Haiku 4.5."""

    root_cause_category: FailureClass = Field(
        description="Canonical failure class from the 6 SRE incident categories."
    )
    offending_service: str = Field(
        description="Exact microservice name that originated the fault (not downstream victim)."
    )
    culprit_deploy_sha: Optional[str] = Field(
        default=None,
        description="Git commit SHA of the offending deployment or config change, or null if non-deploy root cause.",
    )
    cited_runbook_ids: list[str] = Field(
        min_length=1,
        description="List of exact runbook/postmortem IDs (e.g. RB-001) retrieved from the KB supporting this RCA.",
    )
    root_cause_summary: str = Field(
        min_length=15,
        description="Concise technical root cause citing telemetry, logs, deploys, and topology evidence.",
    )
    remediation_action: RemediationActionType = Field(
        description="Safe bounded remediation action type to propose for SRE approval."
    )
    remediation_command: str = Field(
        min_length=5,
        description="Exact proposed command or change ticket payload for human review.",
    )
    confidence: float = Field(ge=0.0, le=1.0, default=0.85)
    requires_human_approval: Literal[True] = Field(
        default=True,
        description="Always True — mutating production actions never execute autonomously.",
    )


class RemediationTicket(BaseModel):
    ticket_id: str
    incident_id: str
    action_type: str
    target_service: str
    rollback_sha: Optional[str] = None
    rationale: str
    cited_runbook_ids: list[str] = Field(default_factory=list)
    status: Literal["PENDING_SRE_APPROVAL", "APPROVED", "REJECTED"] = "PENDING_SRE_APPROVAL"
    requires_human_approval: bool = True
    autonomous_execution_blocked: bool = True
    reviewer: Optional[str] = None
    review_notes: Optional[str] = None


class ToolCallTrace(BaseModel):
    step: str
    tool_name: str
    access_mode: Literal["READ_ONLY", "HUMAN_GATED_WRITE"]
    arguments: dict[str, Any]
    summary: str
    latency_ms: float


class InvestigateRequest(BaseModel):
    incident_id: Optional[str] = None
    service: Optional[str] = None
    alert_title: Optional[str] = None
    severity: Literal["SEV1", "SEV2", "SEV3"] = "SEV1"
    alert_summary: Optional[str] = None
    error_log_snippet: Optional[str] = None
    use_live_bedrock: bool = False


class ApprovalRequest(BaseModel):
    thread_id: str
    approved: bool
    reviewer: str = "oncall-sre@platform.internal"
    notes: str = ""
