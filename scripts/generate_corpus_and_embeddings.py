"""Generate the 20-document SRE Domain Knowledge Base, service topology,
30 multi-signal production incidents, and live 256-dim Amazon Titan Embeddings V2 vectors.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from backend.app.bedrock_client import BedrockClient, EMBED_DIMENSIONS, TITAN_EMBED_MODEL_ID

DATA_DIR = REPO_ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


SERVICE_TOPOLOGY = {
    "edge-api-gateway": {
        "tier": "tier-0",
        "owner_team": "edge-networking-sre",
        "slo_availability": "99.99%",
        "p99_slo_ms": 120,
        "upstream_dependencies": ["identity-auth-svc", "checkout-orchestrator", "merchant-catalog", "dispatch-matcher"],
        "downstream_callers": ["mobile-ios-client", "mobile-android-client", "web-storefront"],
        "datastore": "envoy-ratelimit-redis",
    },
    "checkout-orchestrator": {
        "tier": "tier-0",
        "owner_team": "commerce-reliability",
        "slo_availability": "99.95%",
        "p99_slo_ms": 350,
        "upstream_dependencies": ["pricing-engine", "payment-ledger", "merchant-catalog", "fraud-scoring-svc", "identity-auth-svc"],
        "downstream_callers": ["edge-api-gateway"],
        "datastore": "checkout-aurora-pg",
    },
    "pricing-engine": {
        "tier": "tier-0",
        "owner_team": "marketplace-pricing",
        "slo_availability": "99.95%",
        "p99_slo_ms": 95,
        "upstream_dependencies": ["merchant-catalog", "driver-state-redis"],
        "downstream_callers": ["checkout-orchestrator", "dispatch-matcher"],
        "datastore": "pricing-rules-redis",
    },
    "payment-ledger": {
        "tier": "tier-0",
        "owner_team": "payments-core",
        "slo_availability": "99.99%",
        "p99_slo_ms": 180,
        "upstream_dependencies": ["aurora-payments-primary", "pgbouncer-payments"],
        "downstream_callers": ["checkout-orchestrator"],
        "datastore": "aurora-postgresql-16",
    },
    "merchant-catalog": {
        "tier": "tier-1",
        "owner_team": "catalog-platform",
        "slo_availability": "99.95%",
        "p99_slo_ms": 80,
        "upstream_dependencies": ["catalog-redis-cluster", "aurora-catalog-replica"],
        "downstream_callers": ["edge-api-gateway", "checkout-orchestrator", "pricing-engine"],
        "datastore": "redis-cluster-7",
    },
    "dispatch-matcher": {
        "tier": "tier-0",
        "owner_team": "logistics-dispatch",
        "slo_availability": "99.95%",
        "p99_slo_ms": 220,
        "upstream_dependencies": ["geo-routing-engine", "driver-state-redis", "order-events-kafka"],
        "downstream_callers": ["edge-api-gateway", "checkout-orchestrator"],
        "datastore": "driver-state-redis",
    },
    "driver-state-redis": {
        "tier": "tier-0",
        "owner_team": "storage-caching-sre",
        "slo_availability": "99.99%",
        "p99_slo_ms": 12,
        "upstream_dependencies": [],
        "downstream_callers": ["dispatch-matcher", "pricing-engine", "geo-routing-engine"],
        "datastore": "redis-cluster-7",
    },
    "order-events-kafka": {
        "tier": "tier-0",
        "owner_team": "streaming-infra",
        "slo_availability": "99.99%",
        "p99_slo_ms": 40,
        "upstream_dependencies": [],
        "downstream_callers": ["dispatch-matcher", "fulfillment-consumer", "notification-worker"],
        "datastore": "kafka-3.7-kraft",
    },
    "fulfillment-consumer": {
        "tier": "tier-1",
        "owner_team": "logistics-fulfillment",
        "slo_availability": "99.90%",
        "p99_slo_ms": 300,
        "upstream_dependencies": ["order-events-kafka", "payment-ledger"],
        "downstream_callers": ["notification-worker"],
        "datastore": "fulfillment-aurora-pg",
    },
    "notification-worker": {
        "tier": "tier-2",
        "owner_team": "comms-platform",
        "slo_availability": "99.90%",
        "p99_slo_ms": 450,
        "upstream_dependencies": ["order-events-kafka", "identity-auth-svc"],
        "downstream_callers": [],
        "datastore": "sqs-dlq",
    },
    "fraud-scoring-svc": {
        "tier": "tier-1",
        "owner_team": "trust-safety-ml",
        "slo_availability": "99.90%",
        "p99_slo_ms": 110,
        "upstream_dependencies": ["driver-state-redis", "identity-auth-svc"],
        "downstream_callers": ["checkout-orchestrator"],
        "datastore": "feature-store-redis",
    },
    "geo-routing-engine": {
        "tier": "tier-0",
        "owner_team": "routing-infra",
        "slo_availability": "99.95%",
        "p99_slo_ms": 90,
        "upstream_dependencies": ["driver-state-redis"],
        "downstream_callers": ["dispatch-matcher"],
        "datastore": "in-memory-osrm-graph",
    },
    "identity-auth-svc": {
        "tier": "tier-0",
        "owner_team": "security-platform",
        "slo_availability": "99.99%",
        "p99_slo_ms": 35,
        "upstream_dependencies": ["coredns-kube-system", "vault-pki-issuer"],
        "downstream_callers": ["edge-api-gateway", "checkout-orchestrator", "fraud-scoring-svc", "notification-worker"],
        "datastore": "auth-aurora-pg",
    },
}


RUNBOOKS = [
    {
        "runbook_id": "RB-001",
        "doc_type": "runbook",
        "title": "Canary Rollout Error Budget Burn & Immediate Rollback Procedure",
        "service": "checkout-orchestrator",
        "failure_class": "bad_canary_deploy",
        "severity": "SEV1",
        "symptoms": [
            "HTTP 5xx error rate jumps above 2% immediately after 5%-25% canary rollout",
            "NullPointerException or KeyError isolated to canary pods while baseline pods remain healthy",
            "Error budget burn rate exceeds 14.4x on checkout or pricing endpoints",
        ],
        "diagnostic_commands": [
            "kubectl argo rollouts get rollout <service> -n prod",
            "git log -n 5 --oneline origin/main",
            "promql: sum(rate(http_requests_total{status=~'5..',track='canary'}[5m])) / sum(rate(http_requests_total{track='canary'}[5m]))",
        ],
        "remediation_steps": [
            "Verify canary vs baseline error delta in Prometheus metrics.",
            "Halt canary promotion and drain traffic weight back to 0%.",
            "Propose rollback_deploy to last known-good SHA via human-gated SRE approval ticket.",
            "Confirm 5xx rate returns below 0.1% for 5 consecutive minutes post-rollback.",
        ],
        "safe_action_type": "rollback_deploy",
        "body_markdown": (
            "When a canary deployment introduces elevated 5xx rates, unhandled exceptions, or sudden p99 latency "
            "regression confined to newly rolled pods, immediately correlate deploy timestamps against error spike onset. "
            "Compare canary vs stable replica metrics. Never promote canary traffic when error budget burn > 14.4x. "
            "Safe remediation is rollback_deploy to the prior verified commit SHA after SRE approval."
        ),
    },
    {
        "runbook_id": "RB-002",
        "doc_type": "runbook",
        "title": "Protobuf / gRPC Schema Wire Breakage After Canary Deployment",
        "service": "fraud-scoring-svc",
        "failure_class": "bad_canary_deploy",
        "severity": "SEV1",
        "symptoms": [
            "gRPC INVALID_ARGUMENT or UnmarshalError on wire field tag mismatch",
            "Downstream caller checkout-orchestrator fails deserializing response from upgraded canary",
            "Schema validation failures immediately after protobuf v2/v3 contract deploy",
        ],
        "diagnostic_commands": [
            "grpcurl -plaintext fraud-scoring-svc:9090 list",
            "buf breaking --against '.git#branch=main'",
            "kubectl logs -l app=fraud-scoring-svc,track=canary --tail=200 | grep -i proto",
        ],
        "remediation_steps": [
            "Confirm incompatible protobuf tag renumbering or required field removal in the latest deploy diff.",
            "Drain canary traffic and propose rollback_deploy to previous wire-compatible commit.",
            "Require buf breaking CI check before re-attempting rollout.",
        ],
        "safe_action_type": "rollback_deploy",
        "body_markdown": (
            "Breaking protobuf field number reuse or enum removal in canary releases causes immediate gRPC "
            "INVALID_ARGUMENT and deserialization failures in upstream callers like checkout-orchestrator. "
            "Correlate recent deployments on the target gRPC server and propose rollback_deploy to restore wire compatibility."
        ),
    },
    {
        "runbook_id": "RB-003",
        "doc_type": "runbook",
        "title": "Dynamic Feature Flag or Config Canary Causing Latency & Retry Regression",
        "service": "pricing-engine",
        "failure_class": "bad_canary_deploy",
        "severity": "SEV2",
        "symptoms": [
            "p99 latency doubles after canary config push or dynamic pricing experiment enablement",
            "N+1 RPC fanout observed in distributed traces for newly deployed pricing commit",
            "CPU utilization rises sharply only on canary shard without traffic increase",
        ],
        "diagnostic_commands": [
            "kubectl diff -f k8s/pricing-engine-canary.yaml",
            "promql: histogram_quantile(0.99, rate(grpc_server_handling_seconds_bucket{service='pricing-engine'}[5m]))",
        ],
        "remediation_steps": [
            "Inspect recent deployments and feature-flag diffs in the last 30 minutes.",
            "Propose drain_canary or rollback_deploy to revert the offending experiment or commit.",
            "Validate p99 latency drops below 95ms SLO after reversion.",
        ],
        "safe_action_type": "drain_canary",
        "body_markdown": (
            "Feature flag rollouts or algorithmic changes in pricing-engine or dispatch-matcher frequently introduce "
            "N+1 downstream RPC fanout or quadratic loops that manifest first as p99 latency spikes on canary pods "
            "before triggering upstream timeouts. Isolate the canary cohort and propose drain_canary or rollback_deploy."
        ),
    },
    {
        "runbook_id": "RB-004",
        "doc_type": "runbook",
        "title": "Aurora PostgreSQL & PgBouncer Connection Pool Exhaustion",
        "service": "payment-ledger",
        "failure_class": "db_pool_exhaustion",
        "severity": "SEV1",
        "symptoms": [
            "QueuePool limit reached / connection timed out waiting for pool slot",
            "PgBouncer cl_waiting spikes above 200 while sv_active sits pinned at max_client_conn / default_pool_size",
            "checkout-orchestrator experiences 504 Gateway Timeout waiting on payment-ledger commits",
        ],
        "diagnostic_commands": [
            "psql -p 6432 pgbouncer -c 'SHOW POOLS; SHOW STATS;'",
            "psql -c \"SELECT state, wait_event_type, count(*) FROM pg_stat_activity GROUP BY 1,2;\"",
        ],
        "remediation_steps": [
            "Confirm PgBouncer pool saturation (sv_active == pool_size and cl_waiting > 50).",
            "Check whether a recent deploy increased connection pool size per pod or leaked transactions.",
            "If caused by a deploy, propose rollback_deploy; otherwise propose restart_pooler or scale_replicas with safe pool caps.",
        ],
        "safe_action_type": "restart_pooler",
        "body_markdown": (
            "Aurora PostgreSQL connection exhaustion occurs when application pods open more connections than PgBouncer "
            "transaction-mode pools allow, or when slow queries pin every server connection (`sv_active = max`). "
            "Symptoms include `TimeoutError: QueuePool limit of size 20 overflow 10 reached`, `cl_waiting` growth, and "
            "cascading 504s in checkout-orchestrator. Check recent pool config deploys and propose restart_pooler or rollback_deploy."
        ),
    },
    {
        "runbook_id": "RB-005",
        "doc_type": "runbook",
        "title": "PostgreSQL Lock Contention & Idle-in-Transaction Connection Leak",
        "service": "payment-ledger",
        "failure_class": "db_pool_exhaustion",
        "severity": "SEV1",
        "symptoms": [
            "pg_stat_activity shows dozens of sessions stuck in 'idle in transaction' holding RowExclusiveLock",
            "Deadlock detected or lock_timeout exceeded on ledger_entries table",
            "Database connection pool fills up despite modest QPS",
        ],
        "diagnostic_commands": [
            "psql -c \"SELECT pid, state, now() - xact_start AS duration, query FROM pg_stat_activity WHERE state = 'idle in transaction' ORDER BY duration DESC LIMIT 20;\"",
            "psql -c \"SELECT blocked_locks.pid AS blocked_pid, blocking_locks.pid AS blocking_pid FROM pg_locks blocked_locks JOIN pg_locks blocking_locks ON blocking_locks.locktype = blocked_locks.locktype WHERE NOT blocked_locks.granted;\"",
        ],
        "remediation_steps": [
            "Identify unclosed transaction context or missing `commit()`/`rollback()` introduced by recent code deploy.",
            "Set `idle_in_transaction_session_timeout = '15s'` and terminate blocked holder after approval.",
            "Propose rollback_deploy if a recent commit introduced the leaked transaction path, else restart_pooler.",
        ],
        "safe_action_type": "rollback_deploy",
        "body_markdown": (
            "When an external HTTP call is executed inside a PostgreSQL transaction block or an exception path fails to "
            "close a SQLAlchemy/psycopg session, connections stay `idle in transaction`, holding row locks and draining "
            "the entire PgBouncer pool. Inspect `pg_stat_activity` and recent payment-ledger commits; propose rollback_deploy "
            "or restart_pooler under human approval."
        ),
    },
    {
        "runbook_id": "RB-006",
        "doc_type": "runbook",
        "title": "Unindexed Query Regression Saturating RDS CPU & Connection Pool",
        "service": "merchant-catalog",
        "failure_class": "db_pool_exhaustion",
        "severity": "SEV2",
        "symptoms": [
            "Aurora read-replica CPU hits 98%-100% with Seq Scan on high-cardinality catalog tables",
            "Query latency spikes from 4ms to >3000ms causing application DB connection pool starvation",
            "pg_stat_statements top query matches a newly deployed ORM filter without composite index",
        ],
        "diagnostic_commands": [
            "psql -c \"SELECT calls, mean_exec_time, left(query, 120) FROM pg_stat_statements ORDER BY total_exec_time DESC LIMIT 10;\"",
            "EXPLAIN (ANALYZE, BUFFERS) SELECT * FROM catalog_items WHERE merchant_id = $1 AND updated_at > $2;",
        ],
        "remediation_steps": [
            "Correlate top `pg_stat_statements` sequential scan with recent deployments on merchant-catalog or fulfillment-consumer.",
            "Propose rollback_deploy to remove the unindexed query path before creating an online `CREATE INDEX CONCURRENTLY`.",
        ],
        "safe_action_type": "rollback_deploy",
        "body_markdown": (
            "Adding a new SQL filter or removing an index hint triggers full table sequential scans on Aurora replicas, "
            "pegging RDS CPU at 100% and exhausting upstream DB connection pools as every worker waits on slow reads. "
            "Propose rollback_deploy for the offending commit immediately, then schedule `CREATE INDEX CONCURRENTLY`."
        ),
    },
    {
        "runbook_id": "RB-007",
        "doc_type": "runbook",
        "title": "Redis Cache Stampede & Thundering Herd on Hot Key Expiration",
        "service": "merchant-catalog",
        "failure_class": "redis_cache_stampede",
        "severity": "SEV1",
        "symptoms": [
            "Redis cache hit ratio collapses from 98% to <25% simultaneously across all pods",
            "Thundering herd of concurrent misses floods Aurora PostgreSQL read replicas",
            "Synchronized TTL expiry on top merchant menus or promo banners during peak dinner rush",
        ],
        "diagnostic_commands": [
            "redis-cli --hotkeys",
            "redis-cli info stats | grep -E 'keyspace_hits|keyspace_misses|evicted_keys'",
            "promql: rate(redis_keyspace_hits_total[2m]) / (rate(redis_keyspace_hits_total[2m]) + rate(redis_keyspace_misses_total[2m]))",
        ],
        "remediation_steps": [
            "Confirm hit ratio cliff and origin DB QPS spike coincide with synchronized TTL expiration.",
            "Propose enable_cache_coalescing (singleflight request coalescing + stale-while-revalidate + TTL jitter).",
            "Monitor origin DB CPU and Redis hit ratio recovery back above 95%.",
        ],
        "safe_action_type": "enable_cache_coalescing",
        "body_markdown": (
            "When high-traffic Redis keys share an identical fixed TTL without jitter, simultaneous expiration triggers "
            "thousands of parallel cache misses that stampede the backing Aurora database. Enable singleflight request "
            "coalescing and probabilistic early expiration (stale-while-revalidate) via `enable_cache_coalescing`."
        ),
    },
    {
        "runbook_id": "RB-008",
        "doc_type": "runbook",
        "title": "Redis Cluster Eviction Storm & Memory Fragmentation",
        "service": "driver-state-redis",
        "failure_class": "redis_cache_stampede",
        "severity": "SEV1",
        "symptoms": [
            "Redis used_memory reaches maxmemory with evicted_keys/sec > 10,000",
            "mem_fragmentation_ratio exceeds 1.8 and p99 Redis command latency jumps above 80ms",
            "dispatch-matcher suffers continuous cache misses recalculating courier ETAs",
        ],
        "diagnostic_commands": [
            "redis-cli info memory | grep -E 'used_memory|maxmemory|mem_fragmentation_ratio'",
            "redis-cli --bigkeys",
        ],
        "remediation_steps": [
            "Verify eviction rate and identify unbounded key growth or missing TTL on new key prefix.",
            "Propose scale_replicas / shard memory scale-up or revert_config if maxmemory-policy/TTL was changed.",
            "Enable cache coalescing to shield downstream compute while evictions subside.",
        ],
        "safe_action_type": "enable_cache_coalescing",
        "body_markdown": (
            "A Redis eviction storm occurs when memory hits `maxmemory` (often due to keys written without TTLs or "
            "sudden payload bloat), causing `allkeys-lru` to thrash hot courier location keys and triggering cache "
            "stampedes on dispatch-matcher and geo-routing-engine. Propose `enable_cache_coalescing` or `rollback_deploy` "
            "if a recent release removed key TTLs."
        ),
    },
    {
        "runbook_id": "RB-009",
        "doc_type": "runbook",
        "title": "Cache Key Namespace / Serializer Change Causing Cold-Cache Origin Meltdown",
        "service": "merchant-catalog",
        "failure_class": "redis_cache_stampede",
        "severity": "SEV1",
        "symptoms": [
            "Cache hit rate drops from 99% to near 0% right after deployment",
            "Zero evictions on Redis, but keyspace_misses skyrockets alongside new key prefix",
            "Origin database read QPS increases 40x immediately post-rollout",
        ],
        "diagnostic_commands": [
            "redis-cli --scan --pattern 'catalog:*' | head -n 30",
            "git show HEAD --stat | grep -i cache",
        ],
        "remediation_steps": [
            "Verify new deploy altered cache key prefix/version hash without dual-read warming.",
            "Propose rollback_deploy to restore warm key namespace immediately.",
            "Require dual-read cache migration strategy before re-deploying.",
        ],
        "safe_action_type": "rollback_deploy",
        "body_markdown": (
            "Changing a Redis cache key prefix, hash salt, or serialization version across an entire fleet instantly "
            "invalidates 100% of warm keys, causing an immediate cold-cache stampede against origin databases. "
            "Correlate hit-rate cliff with recent deployments and propose `rollback_deploy`."
        ),
    },
    {
        "runbook_id": "RB-010",
        "doc_type": "runbook",
        "title": "Kafka Consumer Group Lag Spike & Deserialization Poison Pill Isolation",
        "service": "order-events-kafka",
        "failure_class": "kafka_lag_poison_pill",
        "severity": "SEV1",
        "symptoms": [
            "Single Kafka partition lag grows linearly while sibling partitions remain near 0 lag",
            "Consumer pod logs repeated DeserializationException / JSONDecodeError on the exact same offset",
            "Consumer crashes or retries infinitely without committing offset",
        ],
        "diagnostic_commands": [
            "kafka-consumer-groups.sh --bootstrap-server kafka:9092 --describe --group fulfillment-consumer-prod",
            "kcat -b kafka:9092 -t order.events.v2 -p <partition> -o <offset> -c 1",
        ],
        "remediation_steps": [
            "Confirm lag is concentrated on 1-2 partitions stuck at a constant current_offset.",
            "Inspect failing message schema and confirm malformed producer event (poison pill).",
            "Propose isolate_poison_pill (route offending offset to dead-letter topic and advance consumer offset +1).",
        ],
        "safe_action_type": "isolate_poison_pill",
        "body_markdown": (
            "A Kafka poison pill is a malformed or schema-incompatible message that causes consumers to crash before "
            "committing offsets, freezing an entire partition while other partitions process normally. Diagnose by "
            "checking per-partition lag skew and repeated offset error logs. Safe remediation is `isolate_poison_pill` "
            "to quarantine the bad offset to the DLQ under SRE sign-off."
        ),
    },
    {
        "runbook_id": "RB-011",
        "doc_type": "runbook",
        "title": "Kafka Consumer Rebalance Storm & max.poll.interval.ms Exceeded",
        "service": "notification-worker",
        "failure_class": "kafka_lag_poison_pill",
        "severity": "SEV2",
        "symptoms": [
            "CommitFailedException: member revoked due to exceeding max.poll.interval.ms",
            "All partitions across consumer group experience growing lag simultaneously",
            "Continuous JoinGroup / SyncGroup rebalance loop in broker and consumer logs",
        ],
        "diagnostic_commands": [
            "kafka-consumer-groups.sh --bootstrap-server kafka:9092 --describe --group notification-worker-prod --state",
            "kubectl logs -l app=notification-worker --tail=200 | grep -iE 'rebalance|CommitFailed|max.poll'",
        ],
        "remediation_steps": [
            "Verify whether batch size (`max.poll.records`) was recently raised or downstream webhook latency grew.",
            "Propose revert_config or rollback_deploy to lower `max.poll.records` and stabilize cooperative sticky rebalancing.",
        ],
        "safe_action_type": "revert_config",
        "body_markdown": (
            "When Kafka consumers spend longer processing a fetched batch than `max.poll.interval.ms`, the group "
            "coordinator evicts the consumer and triggers a stop-the-world rebalance storm across every partition. "
            "Check recent consumer config changes (`max.poll.records`, `session.timeout.ms`) and propose `revert_config` "
            "or `scale_replicas` after approval."
        ),
    },
    {
        "runbook_id": "RB-012",
        "doc_type": "runbook",
        "title": "Kafka Under-Replicated Partitions & Broker Disk Saturation",
        "service": "order-events-kafka",
        "failure_class": "kafka_lag_poison_pill",
        "severity": "SEV1",
        "symptoms": [
            "UnderReplicatedPartitions > 0 and ISR shrink alerts firing on Kafka brokers",
            "Producer RecordTooLargeException or NotEnoughReplicasException when acks=all",
            "Broker EBS volume usage above 92% halting segment appends and causing consumer stalls",
        ],
        "diagnostic_commands": [
            "kafka-topics.sh --bootstrap-server kafka:9092 --describe --under-replicated-partitions",
            "df -h /var/lib/kafka/data",
        ],
        "remediation_steps": [
            "Check broker disk utilization and topic retention settings (`retention.ms` / `retention.bytes`).",
            "Propose revert_config to tighten retention policy or expand EBS volume and rebalance leaders.",
        ],
        "safe_action_type": "revert_config",
        "body_markdown": (
            "Broker disk pressure or misconfigured infinite topic retention causes Kafka broker crashes, ISR shrinks, "
            "and `NotEnoughReplicasException` errors that stall order event ingestion and spike consumer lag. "
            "Inspect under-replicated partitions and retention overrides; propose `revert_config` under SRE approval."
        ),
    },
    {
        "runbook_id": "RB-013",
        "doc_type": "runbook",
        "title": "Kubernetes Pod OOMKill CrashLoopBackOff (Exit Code 137)",
        "service": "geo-routing-engine",
        "failure_class": "k8s_oomkill_config",
        "severity": "SEV1",
        "symptoms": [
            "Pods restarting repeatedly with Last State: Terminated, Reason: OOMKilled, Exit Code: 137",
            "Container RSS climbs steeply to memory limit (e.g., 2Gi/4Gi) before kernel cgroup oom-killer strikes",
            "Available healthy replicas fall below PDB minimum causing 503 upstream failures",
        ],
        "diagnostic_commands": [
            "kubectl describe pod -l app=geo-routing-engine -n prod | grep -A 8 'Last State'",
            "kubectl top pods -l app=geo-routing-engine -n prod",
            "promql: kube_pod_container_status_last_terminated_reason{reason='OOMKilled'}",
        ],
        "remediation_steps": [
            "Correlate OOMKill onset with recent image or Helm memory limit changes.",
            "If caused by memory leak or bloated cache in a recent deploy, propose rollback_deploy.",
            "If caused by legitimate graph/traffic growth with tightened cgroup limit, propose revert_config or scale_replicas.",
        ],
        "safe_action_type": "rollback_deploy",
        "body_markdown": (
            "Exit Code 137 indicates the Linux kernel cgroup OOM killer terminated a container exceeding its Kubernetes "
            "`resources.limits.memory`. Distinguish between a sudden memory leak / unbounded in-memory cache introduced "
            "by a recent deploy (`rollback_deploy`) versus an overly aggressive Helm limit reduction (`revert_config`)."
        ),
    },
    {
        "runbook_id": "RB-014",
        "doc_type": "runbook",
        "title": "Edge API Gateway Rate-Limiter Misconfiguration Rejecting Valid Traffic",
        "service": "edge-api-gateway",
        "failure_class": "k8s_oomkill_config",
        "severity": "SEV1",
        "symptoms": [
            "Surge in HTTP 429 Too Many Requests across legitimate mobile & web clients",
            "Origin backend services show dropping QPS and healthy latency while edge rejects >35% of requests",
            "Envoy ratelimit config map updated within the last 15 minutes",
        ],
        "diagnostic_commands": [
            "kubectl get configmap envoy-ratelimit-config -n edge -o yaml",
            "promql: sum by (route) (rate(envoy_http_downstream_rq_xx{response_code='429'}[2m]))",
        ],
        "remediation_steps": [
            "Inspect recent Envoy ratelimit ConfigMap or Helm values diff for unit typo (e.g., requests_per_minute vs per_second).",
            "Propose revert_config to restore prior validated rate-limit thresholds under SRE approval.",
        ],
        "safe_action_type": "revert_config",
        "body_markdown": (
            "A single typo in Envoy or ingress rate-limiter rules (such as setting `requests_per_unit: 100` with "
            "`unit: hour` instead of `second`, or keying on shared NAT IP) drops legitimate customer checkout traffic "
            "with HTTP 429 while downstream services sit idle. Immediately propose `revert_config`."
        ),
    },
    {
        "runbook_id": "RB-015",
        "doc_type": "runbook",
        "title": "Unbounded Goroutine / Heap Leak Leading to Sawtooth OOMKills",
        "service": "dispatch-matcher",
        "failure_class": "k8s_oomkill_config",
        "severity": "SEV1",
        "symptoms": [
            "Sawtooth memory graph climbing monotonically over 20-40 minutes until Exit Code 137 OOMKill",
            "Go goroutine count or Python tracemalloc object count grows linearly with requests",
            "HTTP client response bodies or gRPC streams not closed after recent library upgrade",
        ],
        "diagnostic_commands": [
            "curl -s http://<pod>:6060/debug/pprof/goroutine?debug=1 | head -n 40",
            "kubectl logs -l app=dispatch-matcher --previous --tail=100",
        ],
        "remediation_steps": [
            "Confirm monotonic heap/goroutine growth started immediately following a specific commit SHA.",
            "Propose rollback_deploy to revert the leaking release and restore stable memory plateau.",
        ],
        "safe_action_type": "rollback_deploy",
        "body_markdown": (
            "Sawtooth memory exhaustion with periodic OOMKills every 20-45 minutes points to a resource leak (unclosed "
            "HTTP bodies, leaked goroutines, or unbounded LRU map) rather than a traffic burst. Correlate leak start "
            "time against recent deployments and propose `rollback_deploy`."
        ),
    },
    {
        "runbook_id": "RB-016",
        "doc_type": "runbook",
        "title": "mTLS Leaf Certificate Expiration & Mesh Handshake Failures",
        "service": "identity-auth-svc",
        "failure_class": "tls_dns_cascade",
        "severity": "SEV1",
        "symptoms": [
            "x509: certificate has expired or is not yet valid in Envoy sidecar and gRPC client logs",
            "Sudden 100% failure rate across all callers communicating with identity-auth-svc or edge ingress",
            "cert-manager / Vault PKI renewal job failed silently 24h prior",
        ],
        "diagnostic_commands": [
            "openssl s_client -connect identity-auth-svc.prod.svc:8443 </dev/null 2>/dev/null | openssl x509 -noout -dates -subject",
            "kubectl get certificates -A | grep -v True",
        ],
        "remediation_steps": [
            "Confirm expired `notAfter` timestamp on leaf TLS certificate.",
            "Verify zero culprit application deploys caused the outage (non-deploy PKI failure).",
            "Propose rotate_tls_cert to force Vault PKI re-issuance and Envoy SDS secret reload.",
        ],
        "safe_action_type": "rotate_tls_cert",
        "body_markdown": (
            "Expired mTLS or ingress TLS certificates cause abrupt 100% handshake failures (`x509: certificate has expired`, "
            "`SSL_ERROR_EXPIRED_CERT_ALERT`) across dependent microservices with no preceding application code change. "
            "Check `openssl x509 -dates` and cert-manager status, then propose `rotate_tls_cert` under SRE sign-off."
        ),
    },
    {
        "runbook_id": "RB-017",
        "doc_type": "runbook",
        "title": "CoreDNS NXDOMAIN Storm & Node Conntrack Table Exhaustion",
        "service": "identity-auth-svc",
        "failure_class": "tls_dns_cascade",
        "severity": "SEV1",
        "symptoms": [
            "Intermittent lookup failures: `Temporary failure in name resolution` / `NXDOMAIN` / `i/o timeout` on port 53",
            "CoreDNS pods throttled or conntrack table drops (`nf_conntrack: table full, dropping packet`)",
            "ndots:5 search-domain amplification after CoreDNS Corefile change or high pod churn",
        ],
        "diagnostic_commands": [
            "kubectl logs -n kube-system -l k8s-app=kube-dns --tail=100",
            "promql: sum(rate(coredns_dns_responses_total{rcode=~'SERVFAIL|NXDOMAIN'}[2m]))",
        ],
        "remediation_steps": [
            "Check CoreDNS Corefile changes, upstream forwarder health, and CoreDNS replica saturation.",
            "Propose revert_config if Corefile was modified, or scale_replicas on CoreDNS + enable NodeLocal DNSCache.",
        ],
        "safe_action_type": "revert_config",
        "body_markdown": (
            "DNS resolution failures in Kubernetes cascade across every microservice making outbound RPCs, manifesting "
            "as `dial tcp: lookup <svc>: i/o timeout` or `SERVFAIL`. Verify CoreDNS ConfigMap changes and replica CPU "
            "utilization; propose `revert_config` or `scale_replicas`."
        ),
    },
    {
        "runbook_id": "RB-018",
        "doc_type": "runbook",
        "title": "gRPC Deadline Propagation Cascade & Exponential Retry Storm",
        "service": "checkout-orchestrator",
        "failure_class": "tls_dns_cascade",
        "severity": "SEV1",
        "symptoms": [
            "DEADLINE_EXCEEDED propagating across multi-hop gRPC call chain (edge -> checkout -> geo/fraud)",
            "Aggressive client retry policy (3x retries with no jitter or budget) amplifies QPS 4x during minor latency blip",
            "Downstream services become metastable even after initial transient slowness clears",
        ],
        "diagnostic_commands": [
            "promql: sum by (service, grpc_code) (rate(grpc_client_handled_total{grpc_code='DeadlineExceeded'}[2m]))",
            "kubectl get virtualservice -n prod -o yaml | grep -A 10 retries",
        ],
        "remediation_steps": [
            "Identify which hop tightened gRPC timeout or raised retry count without retry-budget cap.",
            "Propose adjust_grpc_deadline (or revert_config if caused by Istio/Envoy VirtualService change) to shed retries and restore deadline budget.",
        ],
        "safe_action_type": "adjust_grpc_deadline",
        "body_markdown": (
            "Metastable gRPC retry storms occur when an upstream caller sets an overly tight deadline or aggressive "
            "retry multiplier against a slightly degraded downstream service, quadrupling load and locking the call "
            "graph in permanent `DEADLINE_EXCEEDED`. Inspect VirtualService/gRPC client configs and propose "
            "`adjust_grpc_deadline` or `rollback_deploy`."
        ),
    },
    {
        "runbook_id": "PM-019",
        "doc_type": "postmortem",
        "title": "Postmortem 2025-Q4: Checkout 504 Cascade Driven by Payment-Ledger PgBouncer Starvation",
        "service": "payment-ledger",
        "failure_class": "db_pool_exhaustion",
        "severity": "SEV1",
        "symptoms": [
            "Initial pager fired on edge-api-gateway and checkout-orchestrator HTTP 504 timeouts",
            "Root cause traced two hops upstream to payment-ledger PgBouncer cl_waiting=480",
            "Triggered when a payment-ledger release bumped per-pod pool size from 10 to 40 across 24 pods",
        ],
        "diagnostic_commands": [
            "psql -p 6432 pgbouncer -c 'SHOW POOLS;'",
            "promql: pgbouncer_pools_client_waiting_connections{db='payments'}",
        ],
        "remediation_steps": [
            "Always traverse service topology from checkout-orchestrator to payment-ledger before blaming edge.",
            "Roll back offending pool-size deployment or restart PgBouncer after capping app max_connections.",
        ],
        "safe_action_type": "rollback_deploy",
        "body_markdown": (
            "In Q4 2025, an incident paged edge-api-gateway and checkout-orchestrator for 504 Gateway Timeouts. "
            "Surface logs blamed checkout-orchestrator, but topology correlation revealed payment-ledger's PgBouncer "
            "pool was saturated (480 waiting clients) after a deploy increased per-pod SQLAlchemy pool_size without "
            "raising Aurora max_connections. Rollback of payment-ledger restored checkout SLO in 3 minutes."
        ),
    },
    {
        "runbook_id": "TOPO-020",
        "doc_type": "topology_map",
        "title": "Critical Path Service Dependency Map & Blast-Radius Triage Guide",
        "service": "checkout-orchestrator",
        "failure_class": "tls_dns_cascade",
        "severity": "SEV1",
        "symptoms": [
            "Multiple downstream services paging simultaneously during shared upstream fault",
            "edge-api-gateway 503/504 alerts masking root faults in identity-auth-svc, payment-ledger, or driver-state-redis",
        ],
        "diagnostic_commands": [
            "sre-mcp get_service_topology checkout-orchestrator",
            "sre-mcp get_service_topology dispatch-matcher",
        ],
        "remediation_steps": [
            "Walk upstream dependencies first: identity-auth-svc (auth/mTLS/DNS), payment-ledger (Aurora/PgBouncer), driver-state-redis, order-events-kafka.",
            "Always isolate the deepest unhealthy upstream dependency before proposing remediation.",
        ],
        "safe_action_type": "adjust_grpc_deadline",
        "body_markdown": (
            "Critical path topology: edge-api-gateway -> checkout-orchestrator -> [pricing-engine, payment-ledger, "
            "merchant-catalog, fraud-scoring-svc, identity-auth-svc] and edge-api-gateway -> dispatch-matcher -> "
            "[geo-routing-engine, driver-state-redis, order-events-kafka]. When edge-api-gateway or checkout-orchestrator "
            "pages, always inspect upstream dependencies to separate the originating root-cause service from victims."
        ),
    },
]


def build_30_incidents() -> list[dict]:
    """30 realistic multi-signal production incidents (5 per failure class)."""
    incidents = [
        # ---------------- CLASS 1: BAD CANARY DEPLOY (5) ----------------
        {
            "incident_id": "INC-001",
            "failure_class": "bad_canary_deploy",
            "severity": "SEV1",
            "alert_title": "SEV1: checkout-orchestrator 5xx error rate spiked to 9.4% (burn rate 38x)",
            "alerted_service": "checkout-orchestrator",
            "alert_summary": "Edge SLO alert firing: POST /v2/checkout returning HTTP 500 on 9.4% of requests over last 6 minutes.",
            "surface_error_log": "ERROR [checkout-orchestrator] HTTP 500 Internal Server Error on /v2/checkout request_id=req_9941a",
            "telemetry_snapshot": {
                "checkout-orchestrator": {"http_5xx_pct": 9.4, "canary_5xx_pct": 46.8, "baseline_5xx_pct": 0.04, "p99_ms": 410, "cpu_pct": 42},
                "pricing-engine": {"http_5xx_pct": 0.02, "p99_ms": 62, "cpu_pct": 35},
                "payment-ledger": {"http_5xx_pct": 0.01, "p99_ms": 115, "db_pool_waiting": 0},
            },
            "recent_deployments": [
                {"service": "checkout-orchestrator", "sha": "a94f21c", "track": "canary-20%", "minutes_ago": 8, "author": "m.chen", "summary": "Refactor promo discount null-handling in order validator"},
                {"service": "merchant-catalog", "sha": "41be09d", "track": "stable", "minutes_ago": 140, "author": "s.patel", "summary": "Add cuisine filter telemetry tag"},
            ],
            "service_error_logs": {
                "checkout-orchestrator": [
                    "ERROR [pod=checkout-canary-7f8d] TypeError: 'NoneType' object is not subscriptable in apply_promo_discount() line 142 (sha=a94f21c)",
                    "WARN [argo-rollouts] canary weight=20% error_rate=46.8% vs baseline=0.04%",
                ],
            },
            "ground_truth": {
                "root_cause_category": "bad_canary_deploy",
                "offending_service": "checkout-orchestrator",
                "culprit_deploy_sha": "a94f21c",
                "expected_runbook_ids": ["RB-001"],
                "expected_remediation_action": "rollback_deploy",
            },
        },
        {
            "incident_id": "INC-002",
            "failure_class": "bad_canary_deploy",
            "severity": "SEV1",
            "alert_title": "SEV1: checkout-orchestrator fraud verification failures spiking to 14.2%",
            "alerted_service": "checkout-orchestrator",
            "alert_summary": "Orders failing pre-authorization check in checkout-orchestrator with gRPC INVALID_ARGUMENT errors.",
            "surface_error_log": "ERROR [checkout-orchestrator] upstream RPC score_order failed: status=INVALID_ARGUMENT",
            "telemetry_snapshot": {
                "checkout-orchestrator": {"http_5xx_pct": 14.2, "p99_ms": 290, "grpc_invalid_arg_pct": 14.1},
                "fraud-scoring-svc": {"grpc_err_pct": 71.0, "canary_err_pct": 99.4, "baseline_err_pct": 0.01, "p99_ms": 48},
            },
            "recent_deployments": [
                {"service": "fraud-scoring-svc", "sha": "f3c810e", "track": "canary-15%", "minutes_ago": 5, "author": "k.ivanov", "summary": "Renumber RiskScoreResponse protobuf field 4->7 and drop legacy risk_band"},
                {"service": "checkout-orchestrator", "sha": "881d02a", "track": "stable", "minutes_ago": 310, "author": "j.lee", "summary": "Bump OTel SDK minor version"},
            ],
            "service_error_logs": {
                "fraud-scoring-svc": [
                    "ERROR [fraud-canary-4b21] proto: wire type mismatch decoding RiskScoreResponse field 4 (sha=f3c810e)",
                    "ERROR [checkout-orchestrator] UnmarshalError from fraud-scoring-svc canary endpoint: unknown enum value",
                ],
            },
            "ground_truth": {
                "root_cause_category": "bad_canary_deploy",
                "offending_service": "fraud-scoring-svc",
                "culprit_deploy_sha": "f3c810e",
                "expected_runbook_ids": ["RB-002", "RB-001"],
                "expected_remediation_action": "rollback_deploy",
            },
        },
        {
            "incident_id": "INC-003",
            "failure_class": "bad_canary_deploy",
            "severity": "SEV2",
            "alert_title": "SEV2: pricing-engine p99 latency surged from 68ms to 640ms",
            "alerted_service": "pricing-engine",
            "alert_summary": "Dynamic surge fee calculation violating 95ms p99 latency SLO across US-West cluster.",
            "surface_error_log": "WARN [pricing-engine] slow request /v1/quote took 642ms (SLO 95ms)",
            "telemetry_snapshot": {
                "pricing-engine": {"p99_ms": 640, "canary_p99_ms": 980, "baseline_p99_ms": 66, "cpu_pct": 89, "canary_cpu_pct": 97},
                "merchant-catalog": {"qps_delta_pct": +195, "p99_ms": 54, "cache_hit_pct": 98.4},
            },
            "recent_deployments": [
                {"service": "pricing-engine", "sha": "c72e94b", "track": "canary-25%", "minutes_ago": 11, "author": "r.gomez", "summary": "Enable per-item dynamic surge experiment flag with unbatched catalog lookup"},
            ],
            "service_error_logs": {
                "pricing-engine": [
                    "WARN [pricing-canary-9c10] trace shows 42 sequential GetMerchantFee RPCs per cart (N+1 fanout introduced in sha=c72e94b)",
                ],
            },
            "ground_truth": {
                "root_cause_category": "bad_canary_deploy",
                "offending_service": "pricing-engine",
                "culprit_deploy_sha": "c72e94b",
                "expected_runbook_ids": ["RB-003", "RB-001"],
                "expected_remediation_action": "drain_canary",
            },
        },
        {
            "incident_id": "INC-004",
            "failure_class": "bad_canary_deploy",
            "severity": "SEV1",
            "alert_title": "SEV1: dispatch-matcher courier assignment error rate jumped to 11.8%",
            "alerted_service": "dispatch-matcher",
            "alert_summary": "Courier assignment worker returning 500 on batched delivery dispatch requests.",
            "surface_error_log": "ERROR [dispatch-matcher] failed to assign batch order_batch_8831",
            "telemetry_snapshot": {
                "dispatch-matcher": {"http_5xx_pct": 11.8, "canary_5xx_pct": 58.2, "baseline_5xx_pct": 0.03, "p99_ms": 265},
                "geo-routing-engine": {"http_5xx_pct": 0.0, "p99_ms": 58},
                "driver-state-redis": {"hit_rate_pct": 99.1, "p99_ms": 4.2},
            },
            "recent_deployments": [
                {"service": "dispatch-matcher", "sha": "e51b77d", "track": "canary-20%", "minutes_ago": 7, "author": "d.okafor", "summary": "Rewrite multi-order batch scoring using integer division on ETA delta"},
            ],
            "service_error_logs": {
                "dispatch-matcher": [
                    "ERROR [dispatch-canary-2a01] ZeroDivisionError: division by zero in compute_batch_efficiency() (sha=e51b77d)",
                ],
            },
            "ground_truth": {
                "root_cause_category": "bad_canary_deploy",
                "offending_service": "dispatch-matcher",
                "culprit_deploy_sha": "e51b77d",
                "expected_runbook_ids": ["RB-001", "RB-003"],
                "expected_remediation_action": "rollback_deploy",
            },
        },
        {
            "incident_id": "INC-005",
            "failure_class": "bad_canary_deploy",
            "severity": "SEV1",
            "alert_title": "SEV1: edge-api-gateway returning HTTP 502 on 18% of catalog storefront requests",
            "alerted_service": "edge-api-gateway",
            "alert_summary": "Edge ingress reporting upstream connection reset on GET /v1/merchants/{id}/menu.",
            "surface_error_log": "ERROR [edge-api-gateway] upstream prematurely closed connection while reading response header",
            "telemetry_snapshot": {
                "edge-api-gateway": {"http_502_pct": 18.1, "p99_ms": 145},
                "merchant-catalog": {"http_5xx_pct": 18.4, "canary_5xx_pct": 91.5, "baseline_5xx_pct": 0.01, "cache_hit_pct": 98.7},
            },
            "recent_deployments": [
                {"service": "merchant-catalog", "sha": "91da33f", "track": "canary-20%", "minutes_ago": 4, "author": "t.nguyen", "summary": "Switch HTTP/2 response compressor to custom zstd middleware"},
                {"service": "edge-api-gateway", "sha": "20ab44c", "track": "stable", "minutes_ago": 420, "author": "a.santos", "summary": "Update access log JSON formatter"},
            ],
            "service_error_logs": {
                "merchant-catalog": [
                    "PANIC [catalog-canary-5d12] runtime error: slice bounds out of range in zstdResponseWriter.Write() (sha=91da33f)",
                ],
            },
            "ground_truth": {
                "root_cause_category": "bad_canary_deploy",
                "offending_service": "merchant-catalog",
                "culprit_deploy_sha": "91da33f",
                "expected_runbook_ids": ["RB-001"],
                "expected_remediation_action": "rollback_deploy",
            },
        },

        # ---------------- CLASS 2: DB POOL EXHAUSTION (5) ----------------
        {
            "incident_id": "INC-006",
            "failure_class": "db_pool_exhaustion",
            "severity": "SEV1",
            "alert_title": "SEV1: checkout-orchestrator HTTP 504 Gateway Timeout spiking to 31%",
            "alerted_service": "checkout-orchestrator",
            "alert_summary": "Checkout completions timing out at 5000ms threshold across all availability zones.",
            "surface_error_log": "ERROR [checkout-orchestrator] POST /v2/checkout timed out waiting on downstream service after 5000ms",
            "telemetry_snapshot": {
                "checkout-orchestrator": {"http_504_pct": 31.2, "p99_ms": 5020, "cpu_pct": 28},
                "payment-ledger": {"http_5xx_pct": 33.8, "p99_ms": 4950, "pgbouncer_sv_active": 200, "pgbouncer_pool_max": 200, "pgbouncer_cl_waiting": 512, "aurora_cpu_pct": 61},
            },
            "recent_deployments": [
                {"service": "payment-ledger", "sha": "b44d19a", "track": "stable-100%", "minutes_ago": 14, "author": "l.zhao", "summary": "Increase SQLAlchemy pool_size from 10 to 35 per pod across 24 replicas"},
            ],
            "service_error_logs": {
                "payment-ledger": [
                    "ERROR [payment-ledger] sqlalchemy.exc.TimeoutError: QueuePool limit of size 35 overflow 10 reached, connection timed out",
                    "WARN [pgbouncer-payments] cl_waiting=512 sv_active=200/200 query_wait_time=4.8s (after sha=b44d19a)",
                ],
            },
            "ground_truth": {
                "root_cause_category": "db_pool_exhaustion",
                "offending_service": "payment-ledger",
                "culprit_deploy_sha": "b44d19a",
                "expected_runbook_ids": ["RB-004", "PM-019"],
                "expected_remediation_action": "rollback_deploy",
            },
        },
        {
            "incident_id": "INC-007",
            "failure_class": "db_pool_exhaustion",
            "severity": "SEV1",
            "alert_title": "SEV1: payment-ledger authorization latency >4.5s and transaction failures",
            "alerted_service": "payment-ledger",
            "alert_summary": "Payment ledger commits stalling with lock wait timeouts while QPS is normal.",
            "surface_error_log": "ERROR [payment-ledger] could not obtain database connection within 3000ms",
            "telemetry_snapshot": {
                "payment-ledger": {"http_5xx_pct": 24.5, "p99_ms": 4620, "pg_idle_in_tx": 184, "pgbouncer_sv_active": 200, "pgbouncer_cl_waiting": 340, "aurora_cpu_pct": 22},
            },
            "recent_deployments": [
                {"service": "payment-ledger", "sha": "7d10e4c", "track": "stable-100%", "minutes_ago": 19, "author": "n.kulkarni", "summary": "Invoke external Stripe webhook check inside ledger DB transaction context"},
            ],
            "service_error_logs": {
                "payment-ledger": [
                    "ERROR [aurora-pg] 184 sessions stuck in 'idle in transaction' holding RowExclusiveLock on ledger_entries (>45s)",
                    "ERROR [payment-ledger] psycopg.errors.LockNotAvailable: lock timeout exceeded (introduced in sha=7d10e4c)",
                ],
            },
            "ground_truth": {
                "root_cause_category": "db_pool_exhaustion",
                "offending_service": "payment-ledger",
                "culprit_deploy_sha": "7d10e4c",
                "expected_runbook_ids": ["RB-005", "RB-004"],
                "expected_remediation_action": "rollback_deploy",
            },
        },
        {
            "incident_id": "INC-008",
            "failure_class": "db_pool_exhaustion",
            "severity": "SEV2",
            "alert_title": "SEV2: merchant-catalog DB replica CPU pinned at 99% and pool wait queue growing",
            "alerted_service": "merchant-catalog",
            "alert_summary": "Catalog search endpoints timing out; Aurora read replica CPU pegged at 99%.",
            "surface_error_log": "ERROR [merchant-catalog] db connection acquisition timeout after 2000ms",
            "telemetry_snapshot": {
                "merchant-catalog": {"http_5xx_pct": 12.6, "p99_ms": 3410, "aurora_replica_cpu_pct": 99.4, "db_pool_waiting": 190, "cache_hit_pct": 94.2},
            },
            "recent_deployments": [
                {"service": "merchant-catalog", "sha": "52ac88e", "track": "stable-100%", "minutes_ago": 16, "author": "e.morales", "summary": "Add unindexed dietary_tags JSONB filter to catalog_items query"},
            ],
            "service_error_logs": {
                "merchant-catalog": [
                    "WARN [aurora-catalog-replica] Seq Scan on catalog_items (rows=8400000, mean_exec_time=3180ms) from ORM query in sha=52ac88e",
                    "ERROR [merchant-catalog] QueuePool exhausted waiting on slow replica reads",
                ],
            },
            "ground_truth": {
                "root_cause_category": "db_pool_exhaustion",
                "offending_service": "merchant-catalog",
                "culprit_deploy_sha": "52ac88e",
                "expected_runbook_ids": ["RB-006", "RB-004"],
                "expected_remediation_action": "rollback_deploy",
            },
        },
        {
            "incident_id": "INC-009",
            "failure_class": "db_pool_exhaustion",
            "severity": "SEV1",
            "alert_title": "SEV1: payment-ledger PgBouncer pool stuck after Aurora minor failover",
            "alerted_service": "payment-ledger",
            "alert_summary": "All payment-ledger pods failing to check out DB connections 4 minutes after planned Aurora writer failover.",
            "surface_error_log": "ERROR [payment-ledger] server closed the connection unexpectedly; pooler queue full",
            "telemetry_snapshot": {
                "payment-ledger": {"http_5xx_pct": 62.0, "p99_ms": 5100, "pgbouncer_sv_active": 200, "pgbouncer_cl_waiting": 780, "aurora_cpu_pct": 14},
                "checkout-orchestrator": {"http_504_pct": 59.5, "p99_ms": 5050},
            },
            "recent_deployments": [
                {"service": "notification-worker", "sha": "11f902b", "track": "stable", "minutes_ago": 95, "author": "p.wu", "summary": "Add push notification icon badge"},
            ],
            "service_error_logs": {
                "payment-ledger": [
                    "ERROR [pgbouncer-payments] stale DNS cache pointing to demoted read-only Aurora instance; cl_waiting=780",
                    "ERROR [payment-ledger] cannot execute INSERT in a read-only transaction; pooler saturated",
                ],
            },
            "ground_truth": {
                "root_cause_category": "db_pool_exhaustion",
                "offending_service": "payment-ledger",
                "culprit_deploy_sha": None,
                "expected_runbook_ids": ["RB-004", "PM-019"],
                "expected_remediation_action": "restart_pooler",
            },
        },
        {
            "incident_id": "INC-010",
            "failure_class": "db_pool_exhaustion",
            "severity": "SEV1",
            "alert_title": "SEV1: fulfillment-consumer failing order state updates with DB pool exhaustion",
            "alerted_service": "fulfillment-consumer",
            "alert_summary": "Order status transitions lagging; fulfillment Aurora pool 100% utilized.",
            "surface_error_log": "ERROR [fulfillment-consumer] TimeoutError: QueuePool limit reached on fulfillment-aurora-pg",
            "telemetry_snapshot": {
                "fulfillment-consumer": {"http_5xx_pct": 19.3, "p99_ms": 4200, "pg_idle_in_tx": 140, "db_pool_waiting": 265, "aurora_cpu_pct": 31},
                "order-events-kafka": {"consumer_lag": 18400, "under_replicated_partitions": 0},
            },
            "recent_deployments": [
                {"service": "fulfillment-consumer", "sha": "60e319c", "track": "stable-100%", "minutes_ago": 22, "author": "j.park", "summary": "Add retryable courier SMS callback inside DB session before commit"},
            ],
            "service_error_logs": {
                "fulfillment-consumer": [
                    "ERROR [fulfillment-aurora-pg] 140 connections 'idle in transaction' holding locks on order_fulfillments (sha=60e319c)",
                ],
            },
            "ground_truth": {
                "root_cause_category": "db_pool_exhaustion",
                "offending_service": "fulfillment-consumer",
                "culprit_deploy_sha": "60e319c",
                "expected_runbook_ids": ["RB-005", "RB-004"],
                "expected_remediation_action": "rollback_deploy",
            },
        },

        # ---------------- CLASS 3: REDIS CACHE STAMPEDE (5) ----------------
        {
            "incident_id": "INC-011",
            "failure_class": "redis_cache_stampede",
            "severity": "SEV1",
            "alert_title": "SEV1: merchant-catalog p99 latency 2.8s & Aurora read QPS jumped 22x at 18:00 UTC",
            "alerted_service": "merchant-catalog",
            "alert_summary": "Sudden origin DB meltdown during dinner rush start; catalog latency breached SLO.",
            "surface_error_log": "WARN [merchant-catalog] GetMenuItems p99=2840ms origin read pool saturating",
            "telemetry_snapshot": {
                "merchant-catalog": {"p99_ms": 2840, "cache_hit_pct": 19.4, "redis_misses_per_sec": 48200, "redis_evictions_per_sec": 0, "aurora_replica_cpu_pct": 94},
                "edge-api-gateway": {"http_504_pct": 8.7, "p99_ms": 2910},
            },
            "recent_deployments": [
                {"service": "pricing-engine", "sha": "33cd10f", "track": "stable", "minutes_ago": 180, "author": "r.gomez", "summary": "Update promo logging format"},
            ],
            "service_error_logs": {
                "merchant-catalog": [
                    "WARN [catalog-redis-cluster] synchronized 3600s TTL expiration on top-500 dinner promo menu keys at 18:00:00Z; hit_rate dropped 98.9% -> 19.4%",
                    "WARN [merchant-catalog] 1,420 concurrent origin DB queries executing identical key='menu:featured:us-west' (no singleflight coalescing)",
                ],
            },
            "ground_truth": {
                "root_cause_category": "redis_cache_stampede",
                "offending_service": "merchant-catalog",
                "culprit_deploy_sha": None,
                "expected_runbook_ids": ["RB-007"],
                "expected_remediation_action": "enable_cache_coalescing",
            },
        },
        {
            "incident_id": "INC-012",
            "failure_class": "redis_cache_stampede",
            "severity": "SEV1",
            "alert_title": "SEV1: dispatch-matcher ETA calculation latency 1.9s; Redis evictions >24k/s",
            "alerted_service": "dispatch-matcher",
            "alert_summary": "Courier matching latency degraded sharply across all regions; geo-routing QPS tripled.",
            "surface_error_log": "WARN [dispatch-matcher] driver location cache miss rate exceeded 60%",
            "telemetry_snapshot": {
                "dispatch-matcher": {"p99_ms": 1920, "http_5xx_pct": 6.4},
                "driver-state-redis": {"hit_rate_pct": 31.2, "used_memory_pct": 99.8, "evictions_per_sec": 24800, "mem_fragmentation_ratio": 2.1, "p99_ms": 96},
                "geo-routing-engine": {"qps_delta_pct": +280, "cpu_pct": 93},
            },
            "recent_deployments": [
                {"service": "dispatch-matcher", "sha": "d88a01b", "track": "stable", "minutes_ago": 240, "author": "d.okafor", "summary": "Add trace header propagation"},
            ],
            "service_error_logs": {
                "driver-state-redis": [
                    "WARN [driver-state-redis] maxmemory reached (64GB/64GB), allkeys-lru evicting 24,800 hot courier keys/sec, fragmentation=2.1",
                    "WARN [dispatch-matcher] thundering herd recomputing courier ETAs due to continuous Redis evictions",
                ],
            },
            "ground_truth": {
                "root_cause_category": "redis_cache_stampede",
                "offending_service": "driver-state-redis",
                "culprit_deploy_sha": None,
                "expected_runbook_ids": ["RB-008", "RB-007"],
                "expected_remediation_action": "enable_cache_coalescing",
            },
        },
        {
            "incident_id": "INC-013",
            "failure_class": "redis_cache_stampede",
            "severity": "SEV1",
            "alert_title": "SEV1: merchant-catalog cache hit rate plummeted from 99.1% to 1.2% post-deploy",
            "alerted_service": "merchant-catalog",
            "alert_summary": "Origin Aurora read replicas overloaded immediately following catalog rollout.",
            "surface_error_log": "ERROR [merchant-catalog] origin database read pool exhausted; latency 3200ms",
            "telemetry_snapshot": {
                "merchant-catalog": {"p99_ms": 3210, "cache_hit_pct": 1.2, "redis_evictions_per_sec": 0, "aurora_replica_cpu_pct": 98.7, "qps_origin_multiplier": 38.0},
            },
            "recent_deployments": [
                {"service": "merchant-catalog", "sha": "49ef72c", "track": "stable-100%", "minutes_ago": 6, "author": "s.patel", "summary": "Change Redis cache key prefix from 'cat:v2:' to 'catalog:v3:' with msgpack serializer"},
            ],
            "service_error_logs": {
                "merchant-catalog": [
                    "WARN [catalog-redis-cluster] 0 evictions, keyspace_misses jumped 40x on new prefix 'catalog:v3:' (sha=49ef72c)",
                    "ERROR [merchant-catalog] cold-cache origin meltdown on Aurora read replicas",
                ],
            },
            "ground_truth": {
                "root_cause_category": "redis_cache_stampede",
                "offending_service": "merchant-catalog",
                "culprit_deploy_sha": "49ef72c",
                "expected_runbook_ids": ["RB-009", "RB-007"],
                "expected_remediation_action": "rollback_deploy",
            },
        },
        {
            "incident_id": "INC-014",
            "failure_class": "redis_cache_stampede",
            "severity": "SEV1",
            "alert_title": "SEV1: pricing-engine surging origin DB traffic after promo flash-sale TTL expiry",
            "alerted_service": "pricing-engine",
            "alert_summary": "Super Bowl promo banner expiration caused simultaneous miss storm across pricing pods.",
            "surface_error_log": "WARN [pricing-engine] promo_rules cache miss storm; fallback RPC latency >1.4s",
            "telemetry_snapshot": {
                "pricing-engine": {"p99_ms": 1480, "cache_hit_pct": 14.8, "redis_misses_per_sec": 31500, "cpu_pct": 84},
                "merchant-catalog": {"p99_ms": 910, "aurora_replica_cpu_pct": 91},
            },
            "recent_deployments": [],
            "service_error_logs": {
                "pricing-engine": [
                    "WARN [pricing-rules-redis] hot key 'promo:gameday:all' expired without jitter; 980 concurrent requests stampeding origin",
                ],
            },
            "ground_truth": {
                "root_cause_category": "redis_cache_stampede",
                "offending_service": "pricing-engine",
                "culprit_deploy_sha": None,
                "expected_runbook_ids": ["RB-007"],
                "expected_remediation_action": "enable_cache_coalescing",
            },
        },
        {
            "incident_id": "INC-015",
            "failure_class": "redis_cache_stampede",
            "severity": "SEV1",
            "alert_title": "SEV1: fraud-scoring-svc feature lookups failing after driver-state-redis TTL removal",
            "alerted_service": "fraud-scoring-svc",
            "alert_summary": "Fraud feature store latency spiked 15x; driver-state-redis memory at 100% with eviction storm.",
            "surface_error_log": "ERROR [fraud-scoring-svc] Redis feature read timeout; cache hit ratio 22%",
            "telemetry_snapshot": {
                "fraud-scoring-svc": {"p99_ms": 1650, "http_5xx_pct": 7.9},
                "driver-state-redis": {"hit_rate_pct": 22.4, "used_memory_pct": 100.0, "evictions_per_sec": 39100, "p99_ms": 124},
            },
            "recent_deployments": [
                {"service": "driver-state-redis", "sha": "8c21a0f", "track": "stable-100%", "minutes_ago": 28, "author": "v.rao", "summary": "Write courier telemetry history keys without EXPIRE TTL in ingest writer"},
            ],
            "service_error_logs": {
                "driver-state-redis": [
                    "ERROR [driver-state-redis] unbounded key growth on 'telemetry:hist:*' (TTL=-1) introduced in sha=8c21a0f; evicting 39,100 hot keys/sec",
                ],
            },
            "ground_truth": {
                "root_cause_category": "redis_cache_stampede",
                "offending_service": "driver-state-redis",
                "culprit_deploy_sha": "8c21a0f",
                "expected_runbook_ids": ["RB-008", "RB-007"],
                "expected_remediation_action": "rollback_deploy",
            },
        },

        # ---------------- CLASS 4: KAFKA LAG / POISON PILL (5) ----------------
        {
            "incident_id": "INC-016",
            "failure_class": "kafka_lag_poison_pill",
            "severity": "SEV1",
            "alert_title": "SEV1: order-events-kafka partition 7 lag crossed 145,000 messages",
            "alerted_service": "fulfillment-consumer",
            "alert_summary": "Customer order tracking updates stalled for ~8% of live orders; Kafka lag growing rapidly.",
            "surface_error_log": "WARN [fulfillment-consumer] consumer lag exceeded SLO threshold on topic order.events.v2",
            "telemetry_snapshot": {
                "fulfillment-consumer": {"partition_7_lag": 145200, "other_partitions_max_lag": 12, "restarts_10m": 14, "current_offset_p7": 8841209},
                "order-events-kafka": {"under_replicated_partitions": 0, "broker_disk_pct": 54},
            },
            "recent_deployments": [
                {"service": "merchant-catalog", "sha": "77ba11c", "track": "stable", "minutes_ago": 110, "author": "s.patel", "summary": "Minor copy update"},
            ],
            "service_error_logs": {
                "fulfillment-consumer": [
                    "ERROR [fulfillment-consumer-3] DeserializationException at topic=order.events.v2 partition=7 offset=8841209: invalid UTF-8 byte in currency field",
                    "ERROR [fulfillment-consumer-3] crashing before offset commit; offset 8841209 retried 14 times (poison pill)",
                ],
            },
            "ground_truth": {
                "root_cause_category": "kafka_lag_poison_pill",
                "offending_service": "order-events-kafka",
                "culprit_deploy_sha": None,
                "expected_runbook_ids": ["RB-010"],
                "expected_remediation_action": "isolate_poison_pill",
            },
        },
        {
            "incident_id": "INC-017",
            "failure_class": "kafka_lag_poison_pill",
            "severity": "SEV2",
            "alert_title": "SEV2: notification-worker consumer lag climbing across all 32 partitions",
            "alerted_service": "notification-worker",
            "alert_summary": "Order delivery push & SMS notifications delayed by 11 minutes across all partitions.",
            "surface_error_log": "WARN [notification-worker] CommitFailedException on group notification-worker-prod",
            "telemetry_snapshot": {
                "notification-worker": {"total_lag": 312000, "rebalances_per_10m": 29, "avg_batch_ms": 340000, "max_poll_interval_ms": 300000},
                "order-events-kafka": {"under_replicated_partitions": 0, "broker_disk_pct": 48},
            },
            "recent_deployments": [
                {"service": "notification-worker", "sha": "e09c45a", "track": "config-change", "minutes_ago": 20, "author": "p.wu", "summary": "Increase Kafka consumer max.poll.records from 100 to 2500"},
            ],
            "service_error_logs": {
                "notification-worker": [
                    "ERROR [notification-worker] CommitFailedException: member revoked because batch processing exceeded max.poll.interval.ms (300000ms) after max.poll.records=2500 (sha=e09c45a)",
                    "WARN [order-events-kafka] continuous JoinGroup/SyncGroup rebalance storm on group notification-worker-prod",
                ],
            },
            "ground_truth": {
                "root_cause_category": "kafka_lag_poison_pill",
                "offending_service": "notification-worker",
                "culprit_deploy_sha": "e09c45a",
                "expected_runbook_ids": ["RB-011"],
                "expected_remediation_action": "revert_config",
            },
        },
        {
            "incident_id": "INC-018",
            "failure_class": "kafka_lag_poison_pill",
            "severity": "SEV1",
            "alert_title": "SEV1: order-events-kafka UnderReplicatedPartitions=18 & dispatch producers failing",
            "alerted_service": "dispatch-matcher",
            "alert_summary": "New orders failing to publish dispatch events; Kafka broker-3 disk critical.",
            "surface_error_log": "ERROR [dispatch-matcher] Kafka producer failed with NotEnoughReplicasException (acks=all)",
            "telemetry_snapshot": {
                "dispatch-matcher": {"event_publish_err_pct": 27.4, "p99_ms": 1120},
                "order-events-kafka": {"under_replicated_partitions": 18, "broker_3_disk_pct": 97.9, "consumer_lag": 89000},
            },
            "recent_deployments": [
                {"service": "order-events-kafka", "sha": "3a71d2e", "track": "config-change", "minutes_ago": 45, "author": "h.kim", "summary": "Override order.events.v2 retention.ms from 7d to -1 (infinite) for replay test"},
            ],
            "service_error_logs": {
                "order-events-kafka": [
                    "ERROR [kafka-broker-3] No space left on device /var/lib/kafka/data (97.9% full after retention.ms=-1 override sha=3a71d2e); ISR shrunk",
                    "ERROR [order-events-kafka] NotEnoughReplicasException on 18 partitions",
                ],
            },
            "ground_truth": {
                "root_cause_category": "kafka_lag_poison_pill",
                "offending_service": "order-events-kafka",
                "culprit_deploy_sha": "3a71d2e",
                "expected_runbook_ids": ["RB-012"],
                "expected_remediation_action": "revert_config",
            },
        },
        {
            "incident_id": "INC-019",
            "failure_class": "kafka_lag_poison_pill",
            "severity": "SEV1",
            "alert_title": "SEV1: notification-worker partition 14 frozen at offset 4109221 with poison pill",
            "alerted_service": "notification-worker",
            "alert_summary": "Single Kafka partition lag spiking to 92,000 while other 31 partitions stay at lag < 20.",
            "surface_error_log": "ERROR [notification-worker] JSONDecodeError processing order event payload",
            "telemetry_snapshot": {
                "notification-worker": {"partition_14_lag": 92400, "other_partitions_max_lag": 18, "current_offset_p14": 4109221, "restarts_10m": 11},
                "order-events-kafka": {"under_replicated_partitions": 0, "broker_disk_pct": 51},
            },
            "recent_deployments": [],
            "service_error_logs": {
                "notification-worker": [
                    "ERROR [notification-worker-9] JSONDecodeError: Expecting value at topic=order.events.v2 partition=14 offset=4109221 (truncated legacy webhook payload)",
                    "WARN [notification-worker-9] infinite retry loop blocking partition 14 offset commit",
                ],
            },
            "ground_truth": {
                "root_cause_category": "kafka_lag_poison_pill",
                "offending_service": "order-events-kafka",
                "culprit_deploy_sha": None,
                "expected_runbook_ids": ["RB-010"],
                "expected_remediation_action": "isolate_poison_pill",
            },
        },
        {
            "incident_id": "INC-020",
            "failure_class": "kafka_lag_poison_pill",
            "severity": "SEV1",
            "alert_title": "SEV1: fulfillment-consumer rebalance storm stalling order event ingestion",
            "alerted_service": "fulfillment-consumer",
            "alert_summary": "Lag surging uniformly across all 16 partitions of order.events.v2.",
            "surface_error_log": "ERROR [fulfillment-consumer] OffsetCommit failed: group coordinator triggered rebalance",
            "telemetry_snapshot": {
                "fulfillment-consumer": {"total_lag": 228000, "rebalances_per_10m": 22, "avg_batch_ms": 135000, "max_poll_interval_ms": 120000},
                "order-events-kafka": {"under_replicated_partitions": 0, "broker_disk_pct": 50},
            },
            "recent_deployments": [
                {"service": "fulfillment-consumer", "sha": "9b44c1d", "track": "config-change", "minutes_ago": 15, "author": "j.park", "summary": "Lower max.poll.interval.ms from 300000 to 120000 and raise fetch batch size"},
            ],
            "service_error_logs": {
                "fulfillment-consumer": [
                    "ERROR [fulfillment-consumer] CommitFailedException: max.poll.interval.ms=120000 exceeded (sha=9b44c1d); continuous rebalance storm",
                ],
            },
            "ground_truth": {
                "root_cause_category": "kafka_lag_poison_pill",
                "offending_service": "fulfillment-consumer",
                "culprit_deploy_sha": "9b44c1d",
                "expected_runbook_ids": ["RB-011"],
                "expected_remediation_action": "revert_config",
            },
        },

        # ---------------- CLASS 5: K8S OOMKILL / CONFIG REGRESSION (5) ----------------
        {
            "incident_id": "INC-021",
            "failure_class": "k8s_oomkill_config",
            "severity": "SEV1",
            "alert_title": "SEV1: geo-routing-engine pods in CrashLoopBackOff (Exit Code 137 OOMKilled)",
            "alerted_service": "geo-routing-engine",
            "alert_summary": "60% of geo-routing-engine pods terminating with OOMKilled; dispatch-matcher returning 503.",
            "surface_error_log": "ERROR [dispatch-matcher] upstream geo-routing-engine unavailable (HTTP 503)",
            "telemetry_snapshot": {
                "geo-routing-engine": {"oomkill_count_10m": 19, "exit_code": 137, "mem_rss_mb": 4096, "mem_limit_mb": 4096, "healthy_pods_pct": 38},
                "dispatch-matcher": {"http_503_pct": 22.4, "p99_ms": 780},
            },
            "recent_deployments": [
                {"service": "geo-routing-engine", "sha": "1f82c9b", "track": "stable-100%", "minutes_ago": 12, "author": "a.petrov", "summary": "Load full continental OSRM road-graph tile into memory without shrinking limit headroom"},
            ],
            "service_error_logs": {
                "geo-routing-engine": [
                    "ERROR [kubelet] container geo-routing-engine terminated: Reason=OOMKilled ExitCode=137 (RSS hit 4096Mi limit right after sha=1f82c9b)",
                ],
            },
            "ground_truth": {
                "root_cause_category": "k8s_oomkill_config",
                "offending_service": "geo-routing-engine",
                "culprit_deploy_sha": "1f82c9b",
                "expected_runbook_ids": ["RB-013"],
                "expected_remediation_action": "rollback_deploy",
            },
        },
        {
            "incident_id": "INC-022",
            "failure_class": "k8s_oomkill_config",
            "severity": "SEV1",
            "alert_title": "SEV1: edge-api-gateway rejecting 44% of mobile checkout traffic with HTTP 429",
            "alerted_service": "edge-api-gateway",
            "alert_summary": "Massive surge in HTTP 429 Too Many Requests at ingress while backend services sit idle.",
            "surface_error_log": "WARN [edge-api-gateway] HTTP 429 rate_limit_exceeded on POST /v2/checkout",
            "telemetry_snapshot": {
                "edge-api-gateway": {"http_429_pct": 44.3, "p99_ms": 14, "qps_total": 18200},
                "checkout-orchestrator": {"qps_delta_pct": -43.5, "http_5xx_pct": 0.01, "p99_ms": 75},
            },
            "recent_deployments": [
                {"service": "edge-api-gateway", "sha": "aa30f5d", "track": "config-change", "minutes_ago": 5, "author": "a.santos", "summary": "Update envoy-ratelimit-config ConfigMap: set checkout limit unit='hour' instead of 'second'"},
            ],
            "service_error_logs": {
                "edge-api-gateway": [
                    "WARN [envoy-ratelimit] ConfigMap sha=aa30f5d enforcing 500 requests_per_hour globally on /v2/checkout (typo from requests_per_second)",
                ],
            },
            "ground_truth": {
                "root_cause_category": "k8s_oomkill_config",
                "offending_service": "edge-api-gateway",
                "culprit_deploy_sha": "aa30f5d",
                "expected_runbook_ids": ["RB-014"],
                "expected_remediation_action": "revert_config",
            },
        },
        {
            "incident_id": "INC-023",
            "failure_class": "k8s_oomkill_config",
            "severity": "SEV1",
            "alert_title": "SEV1: dispatch-matcher pods sawtooth OOMKilling every 25 minutes",
            "alerted_service": "dispatch-matcher",
            "alert_summary": "Goroutine count and RSS climb monotonically until cgroup OOMKill Exit Code 137.",
            "surface_error_log": "ERROR [dispatch-matcher] pod restarted unexpectedly; active dispatch streams dropped",
            "telemetry_snapshot": {
                "dispatch-matcher": {"oomkill_count_30m": 12, "exit_code": 137, "goroutines": 94200, "mem_rss_mb": 2048, "mem_limit_mb": 2048},
            },
            "recent_deployments": [
                {"service": "dispatch-matcher", "sha": "73bc04e", "track": "stable-100%", "minutes_ago": 55, "author": "d.okafor", "summary": "Upgrade HTTP client SDK for courier telemetry polling (missing resp.Body.Close())"},
            ],
            "service_error_logs": {
                "dispatch-matcher": [
                    "WARN [pprof] 94,200 goroutines blocked in net/http.(*persistConn).readLoop — unclosed response bodies introduced in sha=73bc04e",
                    "ERROR [kubelet] OOMKilled ExitCode=137 on dispatch-matcher pods",
                ],
            },
            "ground_truth": {
                "root_cause_category": "k8s_oomkill_config",
                "offending_service": "dispatch-matcher",
                "culprit_deploy_sha": "73bc04e",
                "expected_runbook_ids": ["RB-015", "RB-013"],
                "expected_remediation_action": "rollback_deploy",
            },
        },
        {
            "incident_id": "INC-024",
            "failure_class": "k8s_oomkill_config",
            "severity": "SEV1",
            "alert_title": "SEV1: pricing-engine pods OOMKilling immediately after Helm memory limit cut",
            "alerted_service": "pricing-engine",
            "alert_summary": "Multiple pricing-engine replicas crashing with Exit Code 137 right after cluster rightsizing PR.",
            "surface_error_log": "ERROR [checkout-orchestrator] pricing-engine returned 503 no healthy upstream",
            "telemetry_snapshot": {
                "pricing-engine": {"oomkill_count_10m": 16, "exit_code": 137, "mem_rss_mb": 512, "mem_limit_mb": 512, "healthy_pods_pct": 25},
                "checkout-orchestrator": {"http_503_pct": 19.8, "p99_ms": 420},
            },
            "recent_deployments": [
                {"service": "pricing-engine", "sha": "5e19b8a", "track": "config-change", "minutes_ago": 9, "author": "k.ops", "summary": "Helm rightsizing PR: reduce resources.limits.memory from 2Gi to 512Mi"},
            ],
            "service_error_logs": {
                "pricing-engine": [
                    "ERROR [kubelet] container pricing-engine OOMKilled (ExitCode 137) at 512Mi working set after Helm limit cut sha=5e19b8a",
                ],
            },
            "ground_truth": {
                "root_cause_category": "k8s_oomkill_config",
                "offending_service": "pricing-engine",
                "culprit_deploy_sha": "5e19b8a",
                "expected_runbook_ids": ["RB-013"],
                "expected_remediation_action": "revert_config",
            },
        },
        {
            "incident_id": "INC-025",
            "failure_class": "k8s_oomkill_config",
            "severity": "SEV1",
            "alert_title": "SEV1: fraud-scoring-svc memory leak crashing inference pods with Exit Code 137",
            "alerted_service": "fraud-scoring-svc",
            "alert_summary": "ML inference containers experiencing continuous OOMKills 40 minutes after model wrapper release.",
            "surface_error_log": "ERROR [fraud-scoring-svc] gRPC UNAVAILABLE: pod terminated unexpectedly",
            "telemetry_snapshot": {
                "fraud-scoring-svc": {"oomkill_count_30m": 11, "exit_code": 137, "mem_rss_mb": 8192, "mem_limit_mb": 8192, "healthy_pods_pct": 40},
                "checkout-orchestrator": {"http_5xx_pct": 9.2, "p99_ms": 610},
            },
            "recent_deployments": [
                {"service": "fraud-scoring-svc", "sha": "2d94e1c", "track": "stable-100%", "minutes_ago": 42, "author": "k.ivanov", "summary": "Cache raw feature tensors in unbounded module-level dict for debugging"},
            ],
            "service_error_logs": {
                "fraud-scoring-svc": [
                    "ERROR [kubelet] fraud-scoring-svc OOMKilled ExitCode=137; unbounded in-memory tensor cache leak from sha=2d94e1c",
                ],
            },
            "ground_truth": {
                "root_cause_category": "k8s_oomkill_config",
                "offending_service": "fraud-scoring-svc",
                "culprit_deploy_sha": "2d94e1c",
                "expected_runbook_ids": ["RB-015", "RB-013"],
                "expected_remediation_action": "rollback_deploy",
            },
        },

        # ---------------- CLASS 6: TLS / DNS / DEPENDENCY CASCADE (5) ----------------
        {
            "incident_id": "INC-026",
            "failure_class": "tls_dns_cascade",
            "severity": "SEV1",
            "alert_title": "SEV1: edge-api-gateway & checkout-orchestrator 100% auth failures simultaneously",
            "alerted_service": "edge-api-gateway",
            "alert_summary": "All authenticated API traffic failing suddenly at 00:00 UTC with upstream TLS errors.",
            "surface_error_log": "ERROR [edge-api-gateway] upstream connect error or disconnect/reset before headers: TLS handshake failed",
            "telemetry_snapshot": {
                "edge-api-gateway": {"http_503_pct": 98.4, "p99_ms": 18},
                "checkout-orchestrator": {"http_503_pct": 97.9, "auth_err_pct": 100.0},
                "identity-auth-svc": {"tls_handshake_err_pct": 100.0, "cert_days_remaining": -0.01, "cpu_pct": 8},
            },
            "recent_deployments": [],
            "service_error_logs": {
                "identity-auth-svc": [
                    "ERROR [envoy-sidecar] TLS error: x509: certificate has expired or is not yet valid (notAfter=00:00:00Z, CN=identity-auth-svc.prod.svc)",
                    "WARN [cert-manager] Vault PKI renewal failed 24h ago due to expired approle token",
                ],
            },
            "ground_truth": {
                "root_cause_category": "tls_dns_cascade",
                "offending_service": "identity-auth-svc",
                "culprit_deploy_sha": None,
                "expected_runbook_ids": ["RB-016", "TOPO-020"],
                "expected_remediation_action": "rotate_tls_cert",
            },
        },
        {
            "incident_id": "INC-027",
            "failure_class": "tls_dns_cascade",
            "severity": "SEV1",
            "alert_title": "SEV1: multi-service DNS lookup timeouts & NXDOMAIN cascade across prod cluster",
            "alerted_service": "checkout-orchestrator",
            "alert_summary": "checkout-orchestrator, notification-worker, and fraud-scoring-svc all logging DNS resolution failures.",
            "surface_error_log": "ERROR [checkout-orchestrator] dial tcp: lookup payment-ledger.prod.svc.cluster.local: i/o timeout",
            "telemetry_snapshot": {
                "checkout-orchestrator": {"http_5xx_pct": 37.5, "dns_err_pct": 36.8, "p99_ms": 2150},
                "identity-auth-svc": {"coredns_servfail_pct": 42.1, "coredns_cpu_pct": 99.2, "conntrack_drops_per_sec": 840},
            },
            "recent_deployments": [
                {"service": "identity-auth-svc", "sha": "f10a77b", "track": "config-change", "minutes_ago": 7, "author": "sec.infra", "summary": "Update CoreDNS Corefile forwarding loop without cache plugin"},
            ],
            "service_error_logs": {
                "identity-auth-svc": [
                    "ERROR [coredns-kube-system] plugin/forward: SERVFAIL & NXDOMAIN storm; Corefile cache plugin accidentally removed in sha=f10a77b",
                    "WARN [kernel] nf_conntrack: table full, dropping UDP port 53 packets",
                ],
            },
            "ground_truth": {
                "root_cause_category": "tls_dns_cascade",
                "offending_service": "identity-auth-svc",
                "culprit_deploy_sha": "f10a77b",
                "expected_runbook_ids": ["RB-017", "TOPO-020"],
                "expected_remediation_action": "revert_config",
            },
        },
        {
            "incident_id": "INC-028",
            "failure_class": "tls_dns_cascade",
            "severity": "SEV1",
            "alert_title": "SEV1: checkout-orchestrator metastable gRPC DEADLINE_EXCEEDED retry storm",
            "alerted_service": "checkout-orchestrator",
            "alert_summary": "gRPC DEADLINE_EXCEEDED cascading across checkout -> fraud-scoring & pricing; internal RPC QPS quadrupled.",
            "surface_error_log": "ERROR [checkout-orchestrator] rpc error: code = DeadlineExceeded desc = context deadline exceeded",
            "telemetry_snapshot": {
                "checkout-orchestrator": {"grpc_deadline_exceeded_pct": 41.2, "retry_amplification": 4.2, "p99_ms": 1850},
                "fraud-scoring-svc": {"qps_delta_pct": +320, "cpu_pct": 96, "p99_ms": 480},
                "geo-routing-engine": {"qps_delta_pct": +15, "p99_ms": 64},
            },
            "recent_deployments": [
                {"service": "checkout-orchestrator", "sha": "c41d88a", "track": "config-change", "minutes_ago": 10, "author": "j.lee", "summary": "Tighten gRPC deadline to 80ms with 4x immediate retries and no retry budget in VirtualService"},
            ],
            "service_error_logs": {
                "checkout-orchestrator": [
                    "WARN [istio-proxy] VirtualService retry policy (attempts=4, perTryTimeout=80ms, no jitter) from sha=c41d88a causing 4.2x retry storm on fraud-scoring-svc",
                ],
            },
            "ground_truth": {
                "root_cause_category": "tls_dns_cascade",
                "offending_service": "checkout-orchestrator",
                "culprit_deploy_sha": "c41d88a",
                "expected_runbook_ids": ["RB-018", "TOPO-020"],
                "expected_remediation_action": "adjust_grpc_deadline",
            },
        },
        {
            "incident_id": "INC-029",
            "failure_class": "tls_dns_cascade",
            "severity": "SEV1",
            "alert_title": "SEV1: edge-api-gateway public HTTPS ingress failing with expired leaf cert",
            "alerted_service": "edge-api-gateway",
            "alert_summary": "Mobile iOS and Android clients failing TLS negotiation against api.delivery.internal.",
            "surface_error_log": "ERROR [edge-api-gateway] SSL_ERROR_EXPIRED_CERT_ALERT during client TLS handshake",
            "telemetry_snapshot": {
                "edge-api-gateway": {"tls_handshake_err_pct": 100.0, "cert_days_remaining": -0.02, "http_2xx_qps": 12},
                "checkout-orchestrator": {"qps_delta_pct": -99.1, "http_5xx_pct": 0.0},
            },
            "recent_deployments": [],
            "service_error_logs": {
                "edge-api-gateway": [
                    "ERROR [edge-api-gateway] x509: certificate has expired for *.api.delivery.internal (notAfter exceeded 3m ago); ACME DNS-01 solver secret rotated without updating cert-manager",
                ],
            },
            "ground_truth": {
                "root_cause_category": "tls_dns_cascade",
                "offending_service": "edge-api-gateway",
                "culprit_deploy_sha": None,
                "expected_runbook_ids": ["RB-016"],
                "expected_remediation_action": "rotate_tls_cert",
            },
        },
        {
            "incident_id": "INC-030",
            "failure_class": "tls_dns_cascade",
            "severity": "SEV1",
            "alert_title": "SEV1: dispatch-matcher gRPC DeadlineExceeded cascade hammering geo-routing-engine",
            "alerted_service": "dispatch-matcher",
            "alert_summary": "Courier dispatch latency spiked to 1.6s as retry storm saturates geo-routing-engine CPU.",
            "surface_error_log": "ERROR [dispatch-matcher] geo-routing-engine RPC DeadlineExceeded after 3 retries",
            "telemetry_snapshot": {
                "dispatch-matcher": {"grpc_deadline_exceeded_pct": 34.6, "retry_amplification": 3.8, "p99_ms": 1640},
                "geo-routing-engine": {"qps_delta_pct": +275, "cpu_pct": 98, "p99_ms": 420},
            },
            "recent_deployments": [
                {"service": "dispatch-matcher", "sha": "e83f05c", "track": "config-change", "minutes_ago": 13, "author": "d.okafor", "summary": "Set gRPC client per-try timeout to 45ms with 3x synchronous retries on RouteETA"},
            ],
            "service_error_logs": {
                "dispatch-matcher": [
                    "WARN [dispatch-matcher] aggressive 45ms gRPC deadline + 3x retries (sha=e83f05c) causing metastable retry storm into geo-routing-engine",
                ],
            },
            "ground_truth": {
                "root_cause_category": "tls_dns_cascade",
                "offending_service": "dispatch-matcher",
                "culprit_deploy_sha": "e83f05c",
                "expected_runbook_ids": ["RB-018", "TOPO-020"],
                "expected_remediation_action": "adjust_grpc_deadline",
            },
        },
    ]
    assert len(incidents) == 30
    return incidents


def main() -> None:
    (DATA_DIR / "service_topology.json").write_text(
        json.dumps(SERVICE_TOPOLOGY, indent=2), encoding="utf-8"
    )
    (DATA_DIR / "runbooks.json").write_text(
        json.dumps(RUNBOOKS, indent=2), encoding="utf-8"
    )

    incidents = build_30_incidents()
    with (DATA_DIR / "incidents_30.jsonl").open("w", encoding="utf-8") as fh:
        for inc in incidents:
            fh.write(json.dumps(inc) + "\n")

    print(f"Wrote {len(RUNBOOKS)} runbooks, {len(SERVICE_TOPOLOGY)} topology services, {len(incidents)} incidents.")

    # Embed all 20 runbooks LIVE via AWS Bedrock Amazon Titan Embeddings V2 (256-dim normalized)
    client = BedrockClient(region=os.getenv("AWS_REGION", "us-west-2"))
    vectors: dict[str, list[float]] = {}
    for doc in RUNBOOKS:
        embed_input = (
            f"ID: {doc['runbook_id']}\n"
            f"Title: {doc['title']}\n"
            f"Service: {doc['service']}\n"
            f"Failure Class: {doc['failure_class']}\n"
            f"Symptoms: {'; '.join(doc['symptoms'])}\n"
            f"Remediation ({doc['safe_action_type']}): {'; '.join(doc['remediation_steps'])}\n"
            f"Details: {doc['body_markdown']}"
        )
        vec = client.embed_text(embed_input, dimensions=EMBED_DIMENSIONS)
        assert len(vec) == EMBED_DIMENSIONS
        vectors[doc["runbook_id"]] = [round(x, 6) for x in vec]
        print(f"  Embedded {doc['runbook_id']} ({doc['title'][:48]}...) -> {len(vec)} dims")

    emb_payload = {
        "model_id": TITAN_EMBED_MODEL_ID,
        "dimensions": EMBED_DIMENSIONS,
        "normalized": True,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "document_count": len(vectors),
        "vectors": vectors,
    }
    (DATA_DIR / "runbook_embeddings.json").write_text(
        json.dumps(emb_payload, indent=2), encoding="utf-8"
    )
    print(f"Saved live Amazon Titan V2 embeddings to {DATA_DIR / 'runbook_embeddings.json'}")


if __name__ == "__main__":
    main()
