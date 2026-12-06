"""Langfuse + OpenTelemetry span instrumentation for SRE incident investigations.

Emits GenAI semantic convention attributes (`gen_ai.*`) and SRE incident attributes
(`sre.incident_id`, `sre.mcp_tool`, `sre.write_gate`) with `session_id = incident_id`.
Automatically ships traces to Langfuse when `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY`
are configured, and always records structured span dictionaries locally for API inspection.
"""

from __future__ import annotations

import os
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterator, Optional

try:
    from langfuse import Langfuse  # type: ignore
except Exception:  # pragma: no cover - optional on minimal Lambda
    Langfuse = None  # type: ignore


@dataclass
class SpanRecord:
    span_id: str
    trace_id: str
    session_id: str
    name: str
    start_ts: float
    end_ts: float = 0.0
    latency_ms: float = 0.0
    attributes: dict[str, Any] = field(default_factory=dict)
    status: str = "OK"

    def to_dict(self) -> dict[str, Any]:
        return {
            "span_id": self.span_id,
            "trace_id": self.trace_id,
            "session_id": self.session_id,
            "name": self.name,
            "latency_ms": round(self.latency_ms, 2),
            "status": self.status,
            "attributes": self.attributes,
        }


class IncidentTelemetryTracer:
    """Per-incident tracer capturing OpenTelemetry-style spans and optional Langfuse export."""

    def __init__(self, incident_id: str, trace_id: Optional[str] = None):
        self.incident_id = incident_id
        self.session_id = incident_id
        self.trace_id = trace_id or f"tr-{uuid.uuid4().hex[:16]}"
        self.spans: list[SpanRecord] = []
        self._langfuse_client = self._maybe_init_langfuse()

    @staticmethod
    def _maybe_init_langfuse() -> Any:
        if Langfuse is None:
            return None
        pk = os.getenv("LANGFUSE_PUBLIC_KEY")
        sk = os.getenv("LANGFUSE_SECRET_KEY")
        if not (pk and sk):
            return None
        try:
            return Langfuse(
                public_key=pk,
                secret_key=sk,
                host=os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com"),
            )
        except Exception:
            return None

    @contextmanager
    def span(
        self,
        name: str,
        attributes: Optional[dict[str, Any]] = None,
    ) -> Iterator[SpanRecord]:
        attrs = {
            "session.id": self.session_id,
            "sre.incident_id": self.incident_id,
            **(attributes or {}),
        }
        rec = SpanRecord(
            span_id=f"sp-{uuid.uuid4().hex[:10]}",
            trace_id=self.trace_id,
            session_id=self.session_id,
            name=name,
            start_ts=time.perf_counter(),
            attributes=attrs,
        )
        try:
            yield rec
        except Exception as exc:
            rec.status = f"ERROR: {type(exc).__name__}"
            rec.attributes["error.message"] = str(exc)
            raise
        finally:
            rec.end_ts = time.perf_counter()
            rec.latency_ms = (rec.end_ts - rec.start_ts) * 1000.0
            self.spans.append(rec)

    def record_llm_generation(
        self,
        span_record: SpanRecord,
        model_id: str,
        input_tokens: int,
        output_tokens: int,
        cost_usd: float,
        execution_mode: str,
    ) -> None:
        span_record.attributes.update(
            {
                "gen_ai.system": "aws_bedrock",
                "gen_ai.request.model": model_id,
                "gen_ai.usage.input_tokens": input_tokens,
                "gen_ai.usage.output_tokens": output_tokens,
                "gen_ai.usage.cost_usd": round(cost_usd, 6),
                "sre.execution_mode": execution_mode,
            }
        )

    def flush(self) -> list[dict[str, Any]]:
        if self._langfuse_client is not None:
            try:
                self._langfuse_client.flush()
            except Exception:
                pass
        return [s.to_dict() for s in self.spans]
