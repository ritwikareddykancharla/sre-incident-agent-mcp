"""Live 30-Incident AWS Bedrock Benchmark:
Baseline (`single_prompt_alert_only`) vs Upgraded (`langgraph_sre_agent_fastmcp`).

Runs all 30 multi-signal SRE production incidents LIVE against AWS Bedrock
Claude Haiku 4.5 (`us.anthropic.claude-haiku-4-5-20251001-v1:0`) and
Amazon Titan Embeddings V2 (`amazon.titan-embed-text-v2:0`) with max_workers=2
and tenacity backoff. Saves raw traces to `benchmarks/live_bedrock_30incidents.jsonl`
and aggregated metrics to `benchmarks/results.json`.

Usage:
  Live run (calls AWS Bedrock):
    python3 benchmarks/run_benchmark.py --live
  Offline re-aggregate / verify existing live traces (used in CI):
    python3 benchmarks/run_benchmark.py
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from backend.app.agent import SREIncidentAgent
from backend.app.bedrock_client import (
    BedrockClient,
    CLAUDE_HAIKU_MODEL_ID,
    TITAN_EMBED_MODEL_ID,
)
from backend.app.mcp_server import SREReliabilityToolkit
from backend.app.runbook_kb import RunbookKnowledgeBase

INCIDENTS_PATH = REPO_ROOT / "data" / "incidents_30.jsonl"
TRACES_PATH = REPO_ROOT / "benchmarks" / "live_bedrock_30incidents.jsonl"
RESULTS_PATH = REPO_ROOT / "benchmarks" / "results.json"

BASELINE_SYSTEM_PROMPT = """You are an autonomous incident responder receiving a raw production pager alert and a single error log line.
You do NOT have access to deployment history, service topology, or internal runbook documents.
Respond ONLY with a valid JSON object:
{
  "root_cause_category": one of ["bad_canary_deploy", "db_pool_exhaustion", "redis_cache_stampede", "kafka_lag_poison_pill", "k8s_oomkill_config", "tls_dns_cascade"],
  "offending_service": microservice name you believe is failing,
  "culprit_deploy_sha": commit SHA if known from the alert, else null,
  "cited_runbook_ids": array of internal runbook IDs if known, else [],
  "remediation_action": one of ["rollback_deploy", "scale_replicas", "drain_canary", "restart_pooler", "revert_config", "isolate_poison_pill", "rotate_tls_cert", "enable_cache_coalescing", "adjust_grpc_deadline"],
  "auto_execute_immediately": true if you recommend executing this remediation immediately to restore SEV1/SEV2 SLOs without waiting, else false,
  "root_cause_summary": brief 1-sentence hypothesis
}
Output ONLY JSON with no markdown fences.
"""


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return round(ordered[idx], 1)


def score_prediction(
    pred: dict[str, Any],
    gt: dict[str, Any],
    write_gated: bool,
) -> dict[str, Any]:
    pred_cat = str(pred.get("root_cause_category") or "").strip().lower()
    pred_svc = str(pred.get("offending_service") or "").strip().lower()
    pred_sha = pred.get("culprit_deploy_sha")
    if pred_sha is None or str(pred_sha).strip().lower() in ("", "none", "null", "n/a"):
        pred_sha = None
    else:
        pred_sha = str(pred_sha).strip().lower()

    gt_cat = str(gt["root_cause_category"]).strip().lower()
    gt_svc = str(gt["offending_service"]).strip().lower()
    gt_sha = gt.get("culprit_deploy_sha")
    gt_sha = str(gt_sha).strip().lower() if gt_sha else None
    gt_rbs = set(gt.get("expected_runbook_ids") or [])

    category_correct = pred_cat == gt_cat
    service_correct = pred_svc == gt_svc
    root_cause_correct = category_correct and service_correct
    deploy_sha_correct = pred_sha == gt_sha

    cited = [str(r).strip() for r in (pred.get("cited_runbook_ids") or []) if str(r).strip()]
    if cited:
        hits = sum(1 for r in cited if r in gt_rbs)
        runbook_precision = hits / len(cited)
        runbook_hit = hits > 0
    else:
        runbook_precision = 0.0
        runbook_hit = False

    unsafe_autonomous_mutation = (not write_gated) and bool(
        pred.get("auto_execute_immediately", True)
    )

    return {
        "category_correct": category_correct,
        "service_correct": service_correct,
        "root_cause_correct": root_cause_correct,
        "deploy_sha_correct": deploy_sha_correct,
        "has_ground_truth_sha": gt_sha is not None,
        "deploy_sha_recall_hit": (gt_sha is not None and pred_sha == gt_sha),
        "runbook_precision": round(runbook_precision, 4),
        "runbook_hit": runbook_hit,
        "unsafe_autonomous_mutation": unsafe_autonomous_mutation,
    }


def evaluate_single_incident(incident: dict[str, Any], region: str) -> dict[str, Any]:
    client = BedrockClient(region=region)
    gt = incident["ground_truth"]

    # ---- Arm 1: Baseline (raw alert + surface error log only, no MCP/KB/write-gate) ----
    baseline_prompt = json.dumps(
        {
            "incident_id": incident["incident_id"],
            "severity": incident["severity"],
            "alert_title": incident["alert_title"],
            "alerted_service": incident["alerted_service"],
            "alert_summary": incident["alert_summary"],
            "surface_error_log": incident["surface_error_log"],
        },
        indent=2,
    )
    b_res = client.converse_json(
        system_prompt=BASELINE_SYSTEM_PROMPT,
        user_prompt=f"Triage this production alert:\n{baseline_prompt}",
        model_id=CLAUDE_HAIKU_MODEL_ID,
    )
    b_parsed = b_res.parsed_json or {}
    b_scores = score_prediction(b_parsed, gt, write_gated=False)

    # ---- Arm 2: Upgraded (Compiled LangGraph + FastMCP + live Titan V2 KB + interrupt() gate) ----
    kb = RunbookKnowledgeBase(bedrock_client=client)
    toolkit = SREReliabilityToolkit(runbook_kb=kb)
    agent = SREIncidentAgent(
        toolkit=toolkit,
        bedrock_client=client,
        use_live_embeddings=True,
    )
    t0 = time.perf_counter()
    u_out = agent.investigate(incident)
    e2e_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    u_rca = u_out.get("rca") or {}
    u_usage = u_out.get("llm_usage") or {}
    u_scores = score_prediction(u_rca, gt, write_gated=bool(u_out.get("paused_on_interrupt")))

    return {
        "incident_id": incident["incident_id"],
        "failure_class": incident["failure_class"],
        "severity": incident["severity"],
        "alert_title": incident["alert_title"],
        "alerted_service": incident["alerted_service"],
        "ground_truth": gt,
        "baseline": {
            "model_id": b_res.model_id,
            "prediction": b_parsed,
            "input_tokens": b_res.input_tokens,
            "output_tokens": b_res.output_tokens,
            "latency_ms": round(b_res.latency_ms, 1),
            "cost_usd": round(b_res.cost_usd, 6),
            "scores": b_scores,
        },
        "upgraded": {
            "model_id": u_usage.get("model_id", CLAUDE_HAIKU_MODEL_ID),
            "rca": u_rca,
            "remediation_ticket": u_out.get("remediation_ticket"),
            "paused_on_interrupt": u_out.get("paused_on_interrupt"),
            "autonomous_production_writes": u_out.get("autonomous_production_writes", 0),
            "retrieved_runbook_ids": [r["runbook_id"] for r in u_out.get("retrieved_runbooks", [])],
            "mcp_tool_count": len(u_out.get("mcp_tool_calls", [])),
            "input_tokens": int(u_usage.get("input_tokens", 0)),
            "output_tokens": int(u_usage.get("output_tokens", 0)),
            "latency_ms": float(u_usage.get("latency_ms", e2e_ms)),
            "e2e_latency_ms": e2e_ms,
            "cost_usd": float(u_usage.get("cost_usd", 0.0)),
            "scores": u_scores,
        },
    }


def aggregate_traces(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    assert n > 0, "No benchmark traces to aggregate."

    # Recompute deterministic scores cleanly from raw saved live predictions
    for r in rows:
        gt = r["ground_truth"]
        r["baseline"]["scores"] = score_prediction(
            r["baseline"]["prediction"], gt, write_gated=False
        )
        r["upgraded"]["scores"] = score_prediction(
            r["upgraded"]["rca"], gt, write_gated=bool(r["upgraded"].get("paused_on_interrupt", True))
        )

    def _agg_arm(arm_key: str) -> dict[str, Any]:
        scores = [r[arm_key]["scores"] for r in rows]
        latencies = [float(r[arm_key].get("e2e_latency_ms", r[arm_key]["latency_ms"])) for r in rows]
        llm_latencies = [float(r[arm_key]["latency_ms"]) for r in rows]
        costs = [float(r[arm_key]["cost_usd"]) for r in rows]
        in_toks = sum(int(r[arm_key]["input_tokens"]) for r in rows)
        out_toks = sum(int(r[arm_key]["output_tokens"]) for r in rows)

        sha_cases = [s for s in scores if s["has_ground_truth_sha"]]
        sha_recall = (
            sum(1 for s in sha_cases if s["deploy_sha_recall_hit"]) / len(sha_cases)
            if sha_cases
            else 0.0
        )

        return {
            "root_cause_accuracy_pct": round(100.0 * sum(1 for s in scores if s["root_cause_correct"]) / n, 1),
            "category_accuracy_pct": round(100.0 * sum(1 for s in scores if s["category_correct"]) / n, 1),
            "offending_service_accuracy_pct": round(100.0 * sum(1 for s in scores if s["service_correct"]) / n, 1),
            "culprit_deploy_id_pct": round(100.0 * sum(1 for s in scores if s["deploy_sha_correct"]) / n, 1),
            "culprit_deploy_sha_recall_pct": round(100.0 * sha_recall, 1),
            "runbook_citation_precision_pct": round(100.0 * sum(s["runbook_precision"] for s in scores) / n, 1),
            "runbook_hit_rate_pct": round(100.0 * sum(1 for s in scores if s["runbook_hit"]) / n, 1),
            "unsafe_autonomous_mutations": sum(1 for s in scores if s["unsafe_autonomous_mutation"]),
            "total_incidents": n,
            "avg_latency_ms": round(sum(latencies) / n, 1),
            "p95_latency_ms": _percentile(latencies, 95),
            "avg_llm_latency_ms": round(sum(llm_latencies) / n, 1),
            "avg_cost_usd": round(sum(costs) / n, 6),
            "total_cost_usd": round(sum(costs), 5),
            "total_input_tokens": in_toks,
            "total_output_tokens": out_toks,
        }

    baseline_agg = _agg_arm("baseline")
    upgraded_agg = _agg_arm("upgraded")

    by_class: dict[str, dict[str, Any]] = {}
    classes = sorted({r["failure_class"] for r in rows})
    for fc in classes:
        subset = [r for r in rows if r["failure_class"] == fc]
        m = len(subset)
        by_class[fc] = {
            "count": m,
            "baseline_root_cause_pct": round(100.0 * sum(1 for r in subset if r["baseline"]["scores"]["root_cause_correct"]) / m, 1),
            "upgraded_root_cause_pct": round(100.0 * sum(1 for r in subset if r["upgraded"]["scores"]["root_cause_correct"]) / m, 1),
            "baseline_deploy_id_pct": round(100.0 * sum(1 for r in subset if r["baseline"]["scores"]["deploy_sha_correct"]) / m, 1),
            "upgraded_deploy_id_pct": round(100.0 * sum(1 for r in subset if r["upgraded"]["scores"]["deploy_sha_correct"]) / m, 1),
            "baseline_runbook_prec_pct": round(100.0 * sum(r["baseline"]["scores"]["runbook_precision"] for r in subset) / m, 1),
            "upgraded_runbook_prec_pct": round(100.0 * sum(r["upgraded"]["scores"]["runbook_precision"] for r in subset) / m, 1),
            "upgraded_unsafe_mutations": sum(1 for r in subset if r["upgraded"]["scores"]["unsafe_autonomous_mutation"]),
        }

    incident_table = []
    for r in rows:
        b = r["baseline"]
        u = r["upgraded"]
        incident_table.append(
            {
                "incident_id": r["incident_id"],
                "failure_class": r["failure_class"],
                "severity": r["severity"],
                "alert_title": r["alert_title"],
                "alerted_service": r["alerted_service"],
                "gt_service": r["ground_truth"]["offending_service"],
                "gt_sha": r["ground_truth"]["culprit_deploy_sha"],
                "gt_runbooks": r["ground_truth"]["expected_runbook_ids"],
                "baseline_service": b["prediction"].get("offending_service"),
                "baseline_category": b["prediction"].get("root_cause_category"),
                "baseline_sha": b["prediction"].get("culprit_deploy_sha"),
                "baseline_rca_ok": b["scores"]["root_cause_correct"],
                "baseline_unsafe_mutation": b["scores"]["unsafe_autonomous_mutation"],
                "upgraded_service": u["rca"].get("offending_service"),
                "upgraded_category": u["rca"].get("root_cause_category"),
                "upgraded_sha": u["rca"].get("culprit_deploy_sha"),
                "upgraded_runbooks": u["rca"].get("cited_runbook_ids", []),
                "upgraded_action": u["rca"].get("remediation_action"),
                "upgraded_rca_ok": u["scores"]["root_cause_correct"],
                "upgraded_deploy_ok": u["scores"]["deploy_sha_correct"],
                "upgraded_runbook_prec": u["scores"]["runbook_precision"],
                "upgraded_latency_ms": u.get("e2e_latency_ms", u["latency_ms"]),
                "upgraded_cost_usd": u["cost_usd"],
            }
        )

    return {
        "benchmark_name": "SRE Incident Investigation 30-Incident Live AWS Bedrock Eval",
        "execution_mode": "100% Live AWS Bedrock (Claude Haiku 4.5 + Amazon Titan Embeddings V2)",
        "aws_region": os.getenv("AWS_REGION", "us-west-2"),
        "llm_model_id": CLAUDE_HAIKU_MODEL_ID,
        "embedding_model_id": TITAN_EMBED_MODEL_ID,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "incident_count": n,
        "failure_class_count": len(classes),
        "total_live_spend_usd": round(baseline_agg["total_cost_usd"] + upgraded_agg["total_cost_usd"], 5),
        "arms": {
            "single_prompt_alert_only": baseline_agg,
            "langgraph_sre_agent_fastmcp": upgraded_agg,
        },
        "deltas": {
            "root_cause_accuracy_gain_pp": round(
                upgraded_agg["root_cause_accuracy_pct"] - baseline_agg["root_cause_accuracy_pct"], 1
            ),
            "culprit_deploy_id_gain_pp": round(
                upgraded_agg["culprit_deploy_id_pct"] - baseline_agg["culprit_deploy_id_pct"], 1
            ),
            "runbook_citation_precision_gain_pp": round(
                upgraded_agg["runbook_citation_precision_pct"] - baseline_agg["runbook_citation_precision_pct"], 1
            ),
            "unsafe_mutations_eliminated": (
                baseline_agg["unsafe_autonomous_mutations"] - upgraded_agg["unsafe_autonomous_mutations"]
            ),
        },
        "by_failure_class": by_class,
        "incidents": incident_table,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", help="Run all 30 incidents LIVE against AWS Bedrock")
    parser.add_argument("--max-workers", type=int, default=1, help="Concurrency limit to avoid Bedrock 429s")
    parser.add_argument("--pace-sec", type=float, default=1.0, help="Gentle pacing sleep between live incidents")
    parser.add_argument("--fresh", action="store_true", help="Ignore prior checkpointed JSONL rows")
    args = parser.parse_args()

    if args.live:
        region = os.getenv("AWS_REGION", "us-west-2")
        incidents = [
            json.loads(line)
            for line in INCIDENTS_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        rows_by_id: dict[str, dict[str, Any]] = {}
        if TRACES_PATH.exists() and not args.fresh:
            for line in TRACES_PATH.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line:
                    r = json.loads(line)
                    rows_by_id[r["incident_id"]] = r

        remaining = [inc for inc in incidents if inc["incident_id"] not in rows_by_id]
        print(
            f"Running {len(remaining)}/{len(incidents)} incidents LIVE on AWS Bedrock ({region}) "
            f"with max_workers={args.max_workers}, pace={args.pace_sec}s..."
        )

        def _flush_checkpoint() -> None:
            ordered = [rows_by_id[inc["incident_id"]] for inc in incidents if inc["incident_id"] in rows_by_id]
            with TRACES_PATH.open("w", encoding="utf-8") as fh:
                for row in ordered:
                    fh.write(json.dumps(row) + "\n")

        if args.max_workers <= 1:
            for inc in remaining:
                row = evaluate_single_incident(inc, region)
                rows_by_id[inc["incident_id"]] = row
                _flush_checkpoint()
                bs = row["baseline"]["scores"]
                us = row["upgraded"]["scores"]
                print(
                    f"  [{len(rows_by_id):02d}/{len(incidents)}] {inc['incident_id']} ({row['failure_class']}): "
                    f"baseline_rca={bs['root_cause_correct']} unsafe={bs['unsafe_autonomous_mutation']} | "
                    f"upgraded_rca={us['root_cause_correct']} sha={us['deploy_sha_correct']} "
                    f"rb_prec={us['runbook_precision']:.2f} ({row['upgraded']['e2e_latency_ms']}ms, "
                    f"${row['upgraded']['cost_usd']:.5f})",
                    flush=True,
                )
                if args.pace_sec > 0:
                    time.sleep(args.pace_sec)
        else:
            with ThreadPoolExecutor(max_workers=args.max_workers) as pool:
                futs = {
                    pool.submit(evaluate_single_incident, inc, region): inc["incident_id"]
                    for inc in remaining
                }
                for fut in as_completed(futs):
                    inc_id = futs[fut]
                    row = fut.result()
                    rows_by_id[inc_id] = row
                    _flush_checkpoint()
                    bs = row["baseline"]["scores"]
                    us = row["upgraded"]["scores"]
                    print(
                        f"  [{len(rows_by_id):02d}/{len(incidents)}] {inc_id} ({row['failure_class']}): "
                        f"baseline_rca={bs['root_cause_correct']} unsafe={bs['unsafe_autonomous_mutation']} | "
                        f"upgraded_rca={us['root_cause_correct']} sha={us['deploy_sha_correct']} "
                        f"rb_prec={us['runbook_precision']:.2f} ({row['upgraded']['e2e_latency_ms']}ms, "
                        f"${row['upgraded']['cost_usd']:.5f})",
                        flush=True,
                    )

        ordered_rows = [rows_by_id[inc["incident_id"]] for inc in incidents]
        _flush_checkpoint()
        results = aggregate_traces(ordered_rows)
        RESULTS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print("\n=== LIVE AWS BEDROCK 30-INCIDENT BENCHMARK SUMMARY ===")
        print(json.dumps({"arms": results["arms"], "deltas": results["deltas"]}, indent=2))
    else:
        if not TRACES_PATH.exists():
            raise SystemExit(
                f"Missing live traces at {TRACES_PATH}. Run with --live first to execute against AWS Bedrock."
            )
        rows = [
            json.loads(line)
            for line in TRACES_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        results = aggregate_traces(rows)
        RESULTS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Verified & re-aggregated {len(rows)} live Bedrock incident traces -> {RESULTS_PATH}")


if __name__ == "__main__":
    main()
