"""Domain Operational Knowledge Base: pgvector HNSW + BM25 Reciprocal Rank Fusion (k=60).

Stores 20 SRE runbooks, service dependency topology maps, and historical postmortems
embedded with Amazon Titan Embeddings V2 (256-dim normalized).
Uses PostgreSQL + pgvector when DATABASE_URL is configured, and exact in-memory
cosine + Okapi BM25 + RRF (k=60) over `data/runbook_embeddings.json` in local/CI/Lambda modes.
"""

from __future__ import annotations

import json
import math
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any, Optional

from backend.app.bedrock_client import BedrockClient, TITAN_EMBED_MODEL_ID
from backend.app.schemas import RunbookDocument, RunbookSearchHit

TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_\-\.]{1,}")
RRF_K = 60


def _tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if len(t) > 1]


def _cosine_sim(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


class RunbookKnowledgeBase:
    """Hybrid Dense (Titan V2 cosine / pgvector) + Lexical (BM25 / tsvector) RRF Knowledge Base."""

    def __init__(
        self,
        runbooks_path: Optional[Path] = None,
        embeddings_path: Optional[Path] = None,
        bedrock_client: Optional[BedrockClient] = None,
        database_url: Optional[str] = None,
    ):
        repo_root = Path(__file__).resolve().parents[2]
        self.runbooks_path = runbooks_path or (repo_root / "data" / "runbooks.json")
        self.embeddings_path = embeddings_path or (repo_root / "data" / "runbook_embeddings.json")
        self.bedrock_client = bedrock_client
        self.database_url = database_url or os.getenv("DATABASE_URL")
        self.backend = "pgvector" if self.database_url else "in_memory_titan_rrf"

        self.documents: list[RunbookDocument] = []
        self.docs_by_id: dict[str, RunbookDocument] = {}
        self.embeddings: dict[str, list[float]] = {}
        self.embedding_metadata: dict[str, Any] = {}

        self._doc_tokens: dict[str, list[str]] = {}
        self._doc_tf: dict[str, Counter[str]] = {}
        self._df: Counter[str] = Counter()
        self._avg_dl: float = 1.0

        self._load()

    def _load(self) -> None:
        if self.runbooks_path.exists():
            raw_docs = json.loads(self.runbooks_path.read_text(encoding="utf-8"))
            self.documents = [RunbookDocument(**d) for d in raw_docs]
            self.docs_by_id = {d.runbook_id: d for d in self.documents}

        if self.embeddings_path.exists():
            emb_payload = json.loads(self.embeddings_path.read_text(encoding="utf-8"))
            self.embedding_metadata = {
                k: v for k, v in emb_payload.items() if k != "vectors"
            }
            self.embeddings = {
                rid: [float(x) for x in vec]
                for rid, vec in emb_payload.get("vectors", {}).items()
            }

        total_len = 0
        for doc in self.documents:
            corpus_text = " ".join(
                [
                    doc.runbook_id,
                    doc.title,
                    doc.service,
                    doc.failure_class,
                    " ".join(doc.symptoms),
                    " ".join(doc.diagnostic_commands),
                    " ".join(doc.remediation_steps),
                    doc.body_markdown,
                ]
            )
            tokens = _tokenize(corpus_text)
            self._doc_tokens[doc.runbook_id] = tokens
            self._doc_tf[doc.runbook_id] = Counter(tokens)
            for term in set(tokens):
                self._df[term] += 1
            total_len += len(tokens)
        self._avg_dl = (total_len / len(self.documents)) if self.documents else 1.0

    def get_runbook(self, runbook_id: str) -> Optional[RunbookDocument]:
        return self.docs_by_id.get(runbook_id)

    def list_runbooks(self) -> list[dict[str, Any]]:
        return [d.model_dump() for d in self.documents]

    def _bm25_scores(self, query: str, service: Optional[str] = None) -> dict[str, float]:
        q_tokens = _tokenize(f"{query} {service or ''}")
        n_docs = max(len(self.documents), 1)
        k1 = 1.5
        b = 0.75
        scores: dict[str, float] = {}
        for doc in self.documents:
            dl = max(len(self._doc_tokens.get(doc.runbook_id, [])), 1)
            tf_map = self._doc_tf.get(doc.runbook_id, Counter())
            score = 0.0
            for term in q_tokens:
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                df = self._df.get(term, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = tf + k1 * (1.0 - b + b * (dl / self._avg_dl))
                score += idf * ((tf * (k1 + 1.0)) / denom)
            if service and service.lower() in doc.service.lower():
                score *= 1.08
            scores[doc.runbook_id] = score
        return scores

    def _query_embedding(
        self,
        query: str,
        bm25_scores: dict[str, float],
        use_live_embedding: bool = False,
    ) -> Optional[list[float]]:
        if use_live_embedding and self.bedrock_client is not None:
            try:
                return self.bedrock_client.embed_text(query)
            except Exception:
                pass
        # Offline/CI deterministic pseudo-query vector: BM25-weighted centroid of top-3 real Titan V2 doc vectors
        ranked = sorted(bm25_scores.items(), key=lambda kv: kv[1], reverse=True)
        top = [(rid, s) for rid, s in ranked[:3] if s > 0 and rid in self.embeddings]
        if not top:
            return None
        dim = len(self.embeddings[top[0][0]])
        centroid = [0.0] * dim
        total_w = sum(s for _, s in top) or 1.0
        for rid, s in top:
            w = s / total_w
            vec = self.embeddings[rid]
            for i in range(dim):
                centroid[i] += w * vec[i]
        norm = math.sqrt(sum(x * x for x in centroid)) or 1.0
        return [x / norm for x in centroid]

    def _search_pgvector(
        self, query_vec: list[float], query: str, service: Optional[str], top_k: int
    ) -> Optional[list[RunbookSearchHit]]:
        if not self.database_url:
            return None
        try:
            import psycopg  # type: ignore
        except Exception:
            return None

        vec_literal = "[" + ",".join(f"{x:.6f}" for x in query_vec) + "]"
        sql = """
        WITH dense AS (
            SELECT runbook_id,
                   ROW_NUMBER() OVER (ORDER BY embedding <=> %s::vector) AS dense_rank,
                   1.0 - (embedding <=> %s::vector) AS cosine_sim
            FROM sre_runbooks
            ORDER BY embedding <=> %s::vector
            LIMIT 20
        ),
        lexical AS (
            SELECT runbook_id,
                   ROW_NUMBER() OVER (
                       ORDER BY ts_rank_cd(search_tsv, websearch_to_tsquery('english', %s)) DESC
                   ) AS bm25_rank,
                   ts_rank_cd(search_tsv, websearch_to_tsquery('english', %s)) AS lexical_score
            FROM sre_runbooks
            WHERE search_tsv @@ websearch_to_tsquery('english', %s)
            LIMIT 20
        )
        SELECT r.runbook_id,
               COALESCE(1.0 / (60.0 + d.dense_rank), 0.0) + COALESCE(1.0 / (60.0 + l.bm25_rank), 0.0) AS rrf_score,
               COALESCE(d.cosine_sim, 0.0) AS cosine_sim,
               COALESCE(l.lexical_score, 0.0) AS lexical_score
        FROM sre_runbooks r
        LEFT JOIN dense d ON d.runbook_id = r.runbook_id
        LEFT JOIN lexical l ON l.runbook_id = r.runbook_id
        WHERE d.runbook_id IS NOT NULL OR l.runbook_id IS NOT NULL
        ORDER BY rrf_score DESC
        LIMIT %s;
        """
        try:
            with psycopg.connect(self.database_url) as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        sql,
                        (vec_literal, vec_literal, vec_literal, query, query, query, top_k),
                    )
                    rows = cur.fetchall()
            hits: list[RunbookSearchHit] = []
            for rid, rrf_s, cos_s, lex_s in rows:
                doc = self.docs_by_id.get(rid)
                if not doc:
                    continue
                hits.append(
                    RunbookSearchHit(
                        runbook_id=doc.runbook_id,
                        doc_type=doc.doc_type,
                        title=doc.title,
                        service=doc.service,
                        failure_class=doc.failure_class,
                        severity=doc.severity,
                        rrf_score=round(float(rrf_s), 5),
                        cosine_score=round(float(cos_s), 4),
                        bm25_score=round(float(lex_s), 4),
                        safe_action_type=doc.safe_action_type,
                        excerpt=doc.body_markdown[:320].strip(),
                        remediation_steps=doc.remediation_steps,
                    )
                )
            return hits or None
        except Exception:
            return None

    def search(
        self,
        query: str,
        service: Optional[str] = None,
        top_k: int = 4,
        use_live_embedding: bool = False,
    ) -> list[RunbookSearchHit]:
        """Hybrid Dense (Titan V2 cosine) + BM25 search fused with RRF (k=60)."""
        bm25_scores = self._bm25_scores(query, service=service)
        query_vec = self._query_embedding(
            query=f"{service or ''} {query}".strip(),
            bm25_scores=bm25_scores,
            use_live_embedding=use_live_embedding,
        )

        if self.database_url and query_vec is not None:
            pg_hits = self._search_pgvector(query_vec, query, service, top_k)
            if pg_hits:
                return pg_hits

        cosine_scores: dict[str, float] = {}
        for doc in self.documents:
            vec = self.embeddings.get(doc.runbook_id)
            if query_vec is not None and vec is not None:
                cosine_scores[doc.runbook_id] = _cosine_sim(query_vec, vec)
            else:
                cosine_scores[doc.runbook_id] = 0.0

        dense_ranked = sorted(
            self.documents, key=lambda d: cosine_scores.get(d.runbook_id, 0.0), reverse=True
        )
        bm25_ranked = sorted(
            self.documents, key=lambda d: bm25_scores.get(d.runbook_id, 0.0), reverse=True
        )

        dense_rank_map = {d.runbook_id: idx + 1 for idx, d in enumerate(dense_ranked)}
        bm25_rank_map = {d.runbook_id: idx + 1 for idx, d in enumerate(bm25_ranked)}

        scored: list[tuple[float, RunbookDocument]] = []
        for doc in self.documents:
            rid = doc.runbook_id
            rrf = (1.0 / (RRF_K + dense_rank_map[rid])) + (1.0 / (RRF_K + bm25_rank_map[rid]))
            if service and service.lower() in doc.service.lower():
                rrf += 0.0025
            scored.append((rrf, doc))

        scored.sort(key=lambda item: item[0], reverse=True)
        hits: list[RunbookSearchHit] = []
        for rrf_score, doc in scored[:top_k]:
            hits.append(
                RunbookSearchHit(
                    runbook_id=doc.runbook_id,
                    doc_type=doc.doc_type,
                    title=doc.title,
                    service=doc.service,
                    failure_class=doc.failure_class,
                    severity=doc.severity,
                    rrf_score=round(rrf_score, 5),
                    cosine_score=round(cosine_scores.get(doc.runbook_id, 0.0), 4),
                    bm25_score=round(bm25_scores.get(doc.runbook_id, 0.0), 4),
                    safe_action_type=doc.safe_action_type,
                    excerpt=doc.body_markdown[:320].strip(),
                    remediation_steps=doc.remediation_steps,
                )
            )
        return hits

    def metadata(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "runbook_count": len(self.documents),
            "embedded_count": len(self.embeddings),
            "embedding_model": self.embedding_metadata.get("model_id", TITAN_EMBED_MODEL_ID),
            "embedding_dimensions": self.embedding_metadata.get("dimensions", 256),
            "fusion_algorithm": f"Reciprocal Rank Fusion (k={RRF_K})",
        }
