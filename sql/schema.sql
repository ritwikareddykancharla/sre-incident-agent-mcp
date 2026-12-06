-- Domain Operational Knowledge Base Schema
-- PostgreSQL 16+ with pgvector (HNSW cosine index) + Full-Text Search (tsvector GIN)
-- Powers Reciprocal Rank Fusion (RRF, k=60) hybrid retrieval over SRE runbooks,
-- service dependency maps, and historical postmortems.

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

CREATE TABLE IF NOT EXISTS sre_runbooks (
    runbook_id          TEXT PRIMARY KEY,
    doc_type            TEXT NOT NULL CHECK (doc_type IN ('runbook', 'postmortem', 'topology_map')),
    title               TEXT NOT NULL,
    service             TEXT NOT NULL,
    failure_class       TEXT NOT NULL,
    severity            TEXT NOT NULL CHECK (severity IN ('SEV1', 'SEV2', 'SEV3')),
    symptoms            TEXT[] NOT NULL DEFAULT '{}',
    diagnostic_commands TEXT[] NOT NULL DEFAULT '{}',
    remediation_steps   TEXT[] NOT NULL DEFAULT '{}',
    safe_action_type    TEXT NOT NULL,
    body_markdown       TEXT NOT NULL,
    embedding           vector(256) NOT NULL,
    search_tsv          tsvector GENERATED ALWAYS AS (
                            setweight(to_tsvector('english', coalesce(title, '')), 'A') ||
                            setweight(to_tsvector('english', coalesce(service, '') || ' ' || coalesce(failure_class, '')), 'A') ||
                            setweight(to_tsvector('english', coalesce(body_markdown, '')), 'B')
                        ) STORED,
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_sre_runbooks_embedding_hnsw
    ON sre_runbooks
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

CREATE INDEX IF NOT EXISTS idx_sre_runbooks_tsv_gin
    ON sre_runbooks
    USING gin (search_tsv);

CREATE INDEX IF NOT EXISTS idx_sre_runbooks_service_failure
    ON sre_runbooks (service, failure_class);

-- Approval audit trail for human-gated production remediations (LangGraph interrupt/Command resume)
CREATE TABLE IF NOT EXISTS remediation_approvals (
    ticket_id           TEXT PRIMARY KEY,
    incident_id         TEXT NOT NULL,
    thread_id           TEXT NOT NULL,
    target_service      TEXT NOT NULL,
    action_type         TEXT NOT NULL,
    rollback_sha        TEXT,
    rationale           TEXT NOT NULL,
    cited_runbook_ids   TEXT[] NOT NULL DEFAULT '{}',
    status              TEXT NOT NULL CHECK (status IN ('PENDING_SRE_APPROVAL', 'APPROVED', 'REJECTED')),
    reviewer            TEXT,
    review_notes        TEXT,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    resolved_at         TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS idx_remediation_approvals_incident
    ON remediation_approvals (incident_id, status);

-- Example hybrid Reciprocal Rank Fusion (RRF k=60) query executed when DATABASE_URL is configured:
-- WITH dense AS (
--     SELECT runbook_id,
--            ROW_NUMBER() OVER (ORDER BY embedding <=> $1::vector) AS dense_rank,
--            1 - (embedding <=> $1::vector) AS cosine_sim
--     FROM sre_runbooks
--     ORDER BY embedding <=> $1::vector
--     LIMIT 20
-- ),
-- lexical AS (
--     SELECT runbook_id,
--            ROW_NUMBER() OVER (ORDER BY ts_rank_cd(search_tsv, websearch_to_tsquery('english', $2)) DESC) AS bm25_rank,
--            ts_rank_cd(search_tsv, websearch_to_tsquery('english', $2)) AS lexical_score
--     FROM sre_runbooks
--     WHERE search_tsv @@ websearch_to_tsquery('english', $2)
--     LIMIT 20
-- )
-- SELECT r.runbook_id, r.title, r.service, r.failure_class,
--        COALESCE(1.0 / (60 + d.dense_rank), 0.0) + COALESCE(1.0 / (60 + l.bm25_rank), 0.0) AS rrf_score
-- FROM sre_runbooks r
-- LEFT JOIN dense d ON d.runbook_id = r.runbook_id
-- LEFT JOIN lexical l ON l.runbook_id = r.runbook_id
-- WHERE d.runbook_id IS NOT NULL OR l.runbook_id IS NOT NULL
-- ORDER BY rrf_score DESC
-- LIMIT 5;
