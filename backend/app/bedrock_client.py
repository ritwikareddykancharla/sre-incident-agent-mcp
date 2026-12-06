"""AWS Bedrock client for Claude Haiku 4.5 Converse + Amazon Titan Embeddings V2.

Includes tenacity exponential backoff for Bedrock 429/ThrottlingException resilience,
token/cost accounting, and a RecordedBedrockClient wrapper for budget-safe public replay
of verified live benchmark traces with real live Bedrock fallback for ad-hoc incidents.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential_jitter

CLAUDE_HAIKU_MODEL_ID = os.getenv(
    "BEDROCK_LLM_MODEL_ID", "us.anthropic.claude-haiku-4-5-20251001-v1:0"
)
TITAN_EMBED_MODEL_ID = os.getenv(
    "BEDROCK_EMBED_MODEL_ID", "amazon.titan-embed-text-v2:0"
)
EMBED_DIMENSIONS = 256

# Published AWS Bedrock on-demand pricing (USD per 1M tokens)
HAIKU_INPUT_PER_1M = 1.00
HAIKU_OUTPUT_PER_1M = 5.00
TITAN_EMBED_PER_1M = 0.02


def estimate_haiku_cost_usd(input_tokens: int, output_tokens: int) -> float:
    return (
        (input_tokens / 1_000_000.0) * HAIKU_INPUT_PER_1M
        + (output_tokens / 1_000_000.0) * HAIKU_OUTPUT_PER_1M
    )


def _is_retryable_bedrock_error(exc: BaseException) -> bool:
    if isinstance(exc, ClientError):
        code = exc.response.get("Error", {}).get("Code", "")
        return code in {
            "ThrottlingException",
            "TooManyRequestsException",
            "ServiceUnavailableException",
            "ModelTimeoutException",
            "InternalServerException",
        }
    return False


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Robustly extract a JSON object from LLM text (handles markdown fences)."""
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        parsed = json.loads(text[start : end + 1])
        if isinstance(parsed, dict):
            return parsed
    raise ValueError(f"Could not parse JSON object from model output: {raw_text[:200]}")


@dataclass
class LLMCallResult:
    text: str
    parsed_json: Optional[dict[str, Any]]
    model_id: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    cost_usd: float
    execution_mode: str = "live_aws_bedrock"


class BedrockClient:
    """Real AWS Bedrock Runtime client with exponential backoff."""

    def __init__(self, region: Optional[str] = None):
        self.region = region or os.getenv("AWS_REGION", "us-west-2")
        self._client = None

    @property
    def client(self) -> Any:
        if self._client is None:
            self._client = boto3.client(
                "bedrock-runtime",
                region_name=self.region,
                config=Config(
                    read_timeout=60,
                    connect_timeout=10,
                    retries={"max_attempts": 4, "mode": "adaptive"},
                ),
            )
        return self._client

    @retry(
        retry=retry_if_exception(_is_retryable_bedrock_error),
        wait=wait_exponential_jitter(multiplier=2.0, max=30.0, jitter=1.5),
        stop=stop_after_attempt(8),
        reraise=True,
    )
    def embed_text(self, text: str, dimensions: int = EMBED_DIMENSIONS) -> list[float]:
        body = json.dumps(
            {
                "inputText": text[:8000],
                "dimensions": dimensions,
                "normalize": True,
            }
        )
        resp = self.client.invoke_model(
            modelId=TITAN_EMBED_MODEL_ID,
            body=body,
            contentType="application/json",
            accept="application/json",
        )
        payload = json.loads(resp["body"].read().decode("utf-8"))
        return [float(x) for x in payload["embedding"]]

    @retry(
        retry=retry_if_exception(_is_retryable_bedrock_error),
        wait=wait_exponential_jitter(multiplier=3.0, max=45.0, jitter=2.0),
        stop=stop_after_attempt(10),
        reraise=True,
    )
    def converse_json(
        self,
        system_prompt: str,
        user_prompt: str,
        model_id: str = CLAUDE_HAIKU_MODEL_ID,
        max_tokens: int = 900,
        temperature: float = 0.0,
        incident_id: Optional[str] = None,
    ) -> LLMCallResult:
        t0 = time.perf_counter()
        resp = self.client.converse(
            modelId=model_id,
            system=[{"text": system_prompt}],
            messages=[{"role": "user", "content": [{"text": user_prompt}]}],
            inferenceConfig={"maxTokens": max_tokens, "temperature": temperature},
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        blocks = resp.get("output", {}).get("message", {}).get("content", [])
        text = "\n".join(b.get("text", "") for b in blocks if "text" in b).strip()
        usage = resp.get("usage", {})
        in_tok = int(usage.get("inputTokens", 0))
        out_tok = int(usage.get("outputTokens", 0))
        cost_usd = estimate_haiku_cost_usd(in_tok, out_tok)
        parsed = None
        try:
            parsed = extract_json_object(text)
        except Exception:
            parsed = None
        return LLMCallResult(
            text=text,
            parsed_json=parsed,
            model_id=model_id,
            input_tokens=in_tok,
            output_tokens=out_tok,
            latency_ms=latency_ms,
            cost_usd=cost_usd,
            execution_mode="live_aws_bedrock",
        )


class RecordedBedrockClient(BedrockClient):
    """Serves authentic recorded live Bedrock traces for known benchmark incidents
    and falls back to real live AWS Bedrock for custom / novel incidents.
    """

    def __init__(
        self,
        traces_path: Optional[Path] = None,
        allow_live_fallback: bool = True,
        region: Optional[str] = None,
    ):
        super().__init__(region=region)
        repo_root = Path(__file__).resolve().parents[2]
        self.traces_path = traces_path or (
            repo_root / "benchmarks" / "live_bedrock_30incidents.jsonl"
        )
        self.allow_live_fallback = allow_live_fallback
        self._recorded: dict[str, dict[str, Any]] = {}
        self._load_traces()

    def _load_traces(self) -> None:
        if not self.traces_path.exists():
            return
        for line in self.traces_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            inc_id = row.get("incident_id")
            upgraded = row.get("upgraded")
            if inc_id and isinstance(upgraded, dict) and upgraded.get("rca"):
                self._recorded[inc_id] = upgraded

    def converse_json(
        self,
        system_prompt: str,
        user_prompt: str,
        model_id: str = CLAUDE_HAIKU_MODEL_ID,
        max_tokens: int = 900,
        temperature: float = 0.0,
        incident_id: Optional[str] = None,
    ) -> LLMCallResult:
        if incident_id and incident_id in self._recorded:
            rec = self._recorded[incident_id]
            rca = rec["rca"]
            return LLMCallResult(
                text=json.dumps(rca),
                parsed_json=rca,
                model_id=rec.get("model_id", model_id),
                input_tokens=int(rec.get("input_tokens", 0)),
                output_tokens=int(rec.get("output_tokens", 0)),
                latency_ms=float(rec.get("latency_ms", 0.0)),
                cost_usd=float(rec.get("cost_usd", 0.0)),
                execution_mode="recorded_live_bedrock_trace",
            )
        if self.allow_live_fallback:
            return super().converse_json(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                model_id=model_id,
                max_tokens=max_tokens,
                temperature=temperature,
                incident_id=incident_id,
            )
        raise RuntimeError(
            f"Incident '{incident_id}' not found in recorded traces and live fallback disabled."
        )
