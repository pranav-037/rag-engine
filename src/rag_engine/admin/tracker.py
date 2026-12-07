"""In-memory telemetry, latency tracking, and document registry for the admin dashboard."""

import math
from collections import deque
from typing import Optional

from rag_engine.admin.models import (
    DashboardOverview,
    DocumentRecord,
    IngestionSummary,
    LatencyStats,
    ModePerformance,
    QueryMetric,
    RetrievalPerformanceStats,
    SystemLatencyReport,
)
from rag_engine.ingestion.models import IngestionResult
from rag_engine.security.models import DocumentAccessPolicy


def compute_latency_stats(samples: list[float]) -> LatencyStats:
    """Compute count, avg, p50, p95, min, max for a list of millisecond timings."""
    if not samples:
        return LatencyStats()
    ordered = sorted(samples)
    n = len(ordered)
    p50_idx = min(n - 1, math.ceil(0.50 * n) - 1)
    p95_idx = min(n - 1, math.ceil(0.95 * n) - 1)
    return LatencyStats(
        count=n,
        avg_ms=round(sum(ordered) / n, 2),
        p50_ms=round(ordered[p50_idx], 2),
        p95_ms=round(ordered[p95_idx], 2),
        min_ms=round(ordered[0], 2),
        max_ms=round(ordered[-1], 2),
    )


class SystemTracker:
    """Tracks document ingestion status, permissions, queries, and system latency."""

    def __init__(self, max_history: int = 500) -> None:
        self._documents: dict[str, DocumentRecord] = {}
        self._queries: deque[QueryMetric] = deque(maxlen=max_history)
        self._latencies: dict[str, deque[float]] = {
            "ingestion": deque(maxlen=max_history),
            "retrieval": deque(maxlen=max_history),
            "generation": deque(maxlen=max_history),
        }

    def record_ingestion(
        self,
        result: IngestionResult,
        policy: DocumentAccessPolicy,
        latency_ms: float,
    ) -> DocumentRecord:
        """Record a successful or empty document ingestion."""
        record = DocumentRecord(
            doc_id=result.doc_id,
            filename=result.filename,
            file_type=result.file_type.value,
            status=result.status,
            page_count=result.page_count,
            ocr_pages=result.ocr_pages,
            sections_detected=result.sections_detected,
            chunks_created=result.chunks_created,
            vectors_stored=result.vectors_stored,
            owner_id=policy.owner_id,
            visibility=policy.visibility,
            allowed_users=list(policy.allowed_users),
            allowed_roles=[r.value for r in policy.allowed_roles],
            allowed_groups=list(policy.allowed_groups),
            latency_ms=round(latency_ms, 2),
        )
        self._documents[result.doc_id] = record
        self._latencies["ingestion"].append(latency_ms)
        return record

    def record_ingestion_failure(
        self,
        filename: str,
        error: str,
        owner_id: Optional[str],
        latency_ms: float,
    ) -> DocumentRecord:
        """Record a failed ingestion attempt so admins can inspect it."""
        doc_id = f"failed_{filename}_{len(self._documents) + 1}"
        record = DocumentRecord(
            doc_id=doc_id,
            filename=filename,
            file_type="unknown",
            status="failed",
            owner_id=owner_id,
            latency_ms=round(latency_ms, 2),
            error=error,
        )
        self._documents[doc_id] = record
        self._latencies["ingestion"].append(latency_ms)
        return record

    def update_permissions(
        self,
        doc_id: str,
        policy: DocumentAccessPolicy,
    ) -> Optional[DocumentRecord]:
        """Update stored permission fields for doc_id if tracked."""
        record = self._documents.get(doc_id)
        if record is None:
            return None
        updated = record.model_copy(
            update={
                "visibility": policy.visibility,
                "allowed_users": list(policy.allowed_users),
                "allowed_roles": [r.value for r in policy.allowed_roles],
                "allowed_groups": list(policy.allowed_groups),
            }
        )
        self._documents[doc_id] = updated
        return updated

    def remove_document(self, doc_id: str) -> None:
        """Remove a deleted document from the active registry."""
        self._documents.pop(doc_id, None)

    def list_documents(self) -> list[DocumentRecord]:
        """Return tracked documents, newest first."""
        return sorted(self._documents.values(), key=lambda d: d.ingested_at, reverse=True)

    def record_query(
        self,
        query: str,
        mode: str,
        reranked: bool,
        total_results: int,
        top_score: Optional[float],
        latency_ms: float,
        user_id: Optional[str] = None,
        username: Optional[str] = None,
        sufficient_evidence: Optional[bool] = None,
        stage: str = "retrieval",
    ) -> QueryMetric:
        """Record a retrieval or generation query metric and latency sample."""
        preview = query.strip()[:120] + ("..." if len(query.strip()) > 120 else "")
        metric = QueryMetric(
            user_id=user_id,
            username=username,
            query_preview=preview,
            mode=mode,
            reranked=reranked,
            total_results=total_results,
            top_score=round(top_score, 4) if top_score is not None else None,
            latency_ms=round(latency_ms, 2),
            sufficient_evidence=sufficient_evidence,
        )
        self._queries.append(metric)
        if stage in self._latencies:
            self._latencies[stage].append(latency_ms)
        return metric

    def recent_queries(self, limit: int = 50) -> list[QueryMetric]:
        """Return recent queries, newest first."""
        items = list(self._queries)
        items.reverse()
        return items[:limit]

    def retrieval_performance(self) -> RetrievalPerformanceStats:
        """Compute aggregated retrieval performance metrics."""
        queries = list(self._queries)
        if not queries:
            return RetrievalPerformanceStats()

        total = len(queries)
        scores = [q.top_score for q in queries if q.top_score is not None]
        reranked_count = sum(1 for q in queries if q.reranked)
        zero_count = sum(1 for q in queries if q.total_results == 0)

        by_mode_map: dict[str, list[QueryMetric]] = {}
        for q in queries:
            by_mode_map.setdefault(q.mode, []).append(q)

        by_mode = []
        for mode, items in sorted(by_mode_map.items()):
            mode_scores = [i.top_score for i in items if i.top_score is not None]
            by_mode.append(
                ModePerformance(
                    mode=mode,
                    query_count=len(items),
                    avg_latency_ms=round(sum(i.latency_ms for i in items) / len(items), 2),
                    avg_top_score=round(sum(mode_scores) / len(mode_scores), 4) if mode_scores else 0.0,
                )
            )

        return RetrievalPerformanceStats(
            total_queries=total,
            avg_top_score=round(sum(scores) / len(scores), 4) if scores else 0.0,
            reranked_percentage=round(100.0 * reranked_count / total, 1),
            zero_result_rate=round(100.0 * zero_count / total, 1),
            by_mode=by_mode,
        )

    def system_latency(self) -> SystemLatencyReport:
        """Compute latency stats per stage and overall."""
        ing = list(self._latencies["ingestion"])
        ret = list(self._latencies["retrieval"])
        gen = list(self._latencies["generation"])
        return SystemLatencyReport(
            ingestion=compute_latency_stats(ing),
            retrieval=compute_latency_stats(ret),
            generation=compute_latency_stats(gen),
            overall=compute_latency_stats(ing + ret + gen),
        )

    def ingestion_summary(self) -> IngestionSummary:
        """Compute ingestion status counts."""
        docs = list(self._documents.values())
        return IngestionSummary(
            total_documents=len(docs),
            succeeded=sum(1 for d in docs if d.status == "success"),
            empty=sum(1 for d in docs if d.status == "empty"),
            failed=sum(1 for d in docs if d.status == "failed"),
            total_ocr_pages=sum(d.ocr_pages for d in docs),
            total_chunks=sum(d.chunks_created for d in docs),
        )

    def overview(self, collection_stats: dict, limit: int = 25) -> DashboardOverview:
        """Build a complete DashboardOverview snapshot."""
        return DashboardOverview(
            collection_stats=collection_stats,
            ingestion_summary=self.ingestion_summary(),
            retrieval_performance=self.retrieval_performance(),
            system_latency=self.system_latency(),
            recent_documents=self.list_documents()[:limit],
            recent_queries=self.recent_queries(limit=limit),
        )
