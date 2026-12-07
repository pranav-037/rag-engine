"""Data models for administrative dashboard telemetry, documents, and performance."""

from datetime import datetime, timezone
from typing import Optional

from pydantic import BaseModel, Field

from rag_engine.security.models import DocumentAccessPolicy, Role


class DocumentRecord(BaseModel):
    """Tracked ingestion and permission record for a document."""

    doc_id: str
    filename: str
    file_type: str
    status: str = "success"
    page_count: int = 1
    ocr_pages: int = 0
    sections_detected: int = 0
    chunks_created: int = 0
    vectors_stored: int = 0
    owner_id: Optional[str] = None
    visibility: str = "internal"
    allowed_users: list[str] = Field(default_factory=list)
    allowed_roles: list[str] = Field(default_factory=list)
    allowed_groups: list[str] = Field(default_factory=list)
    ingested_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    latency_ms: float = 0.0
    error: Optional[str] = None


class UpdatePermissionsRequest(BaseModel):
    """Request payload to update document-level permissions."""

    visibility: str = Field(..., pattern="^(public|internal|restricted)$")
    allowed_users: list[str] = Field(default_factory=list)
    allowed_roles: list[Role] = Field(default_factory=list)
    allowed_groups: list[str] = Field(default_factory=list)

    def to_policy(self, owner_id: Optional[str] = None) -> DocumentAccessPolicy:
        """Convert to DocumentAccessPolicy."""
        return DocumentAccessPolicy(
            owner_id=owner_id,
            visibility=self.visibility,
            allowed_users=self.allowed_users,
            allowed_roles=self.allowed_roles,
            allowed_groups=self.allowed_groups,
        )


class QueryMetric(BaseModel):
    """Telemetry record for a single retrieval or generation query."""

    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    user_id: Optional[str] = None
    username: Optional[str] = None
    query_preview: str
    mode: str
    reranked: bool
    total_results: int
    top_score: Optional[float] = None
    latency_ms: float
    sufficient_evidence: Optional[bool] = None


class LatencyStats(BaseModel):
    """Aggregated latency percentiles in milliseconds."""

    count: int = 0
    avg_ms: float = 0.0
    p50_ms: float = 0.0
    p95_ms: float = 0.0
    min_ms: float = 0.0
    max_ms: float = 0.0


class ModePerformance(BaseModel):
    """Per-retrieval-mode performance breakdown."""

    mode: str
    query_count: int = 0
    avg_latency_ms: float = 0.0
    avg_top_score: float = 0.0


class RetrievalPerformanceStats(BaseModel):
    """Aggregated retrieval quality and performance metrics."""

    total_queries: int = 0
    avg_top_score: float = 0.0
    reranked_percentage: float = 0.0
    zero_result_rate: float = 0.0
    by_mode: list[ModePerformance] = Field(default_factory=list)


class SystemLatencyReport(BaseModel):
    """System-wide latency breakdown by pipeline stage."""

    ingestion: LatencyStats
    retrieval: LatencyStats
    generation: LatencyStats
    overall: LatencyStats


class IngestionSummary(BaseModel):
    """Summary counts of document ingestion statuses."""

    total_documents: int = 0
    succeeded: int = 0
    empty: int = 0
    failed: int = 0
    total_ocr_pages: int = 0
    total_chunks: int = 0


class DashboardOverview(BaseModel):
    """Complete snapshot powering the Administrative Dashboard."""

    collection_stats: dict
    ingestion_summary: IngestionSummary
    retrieval_performance: RetrievalPerformanceStats
    system_latency: SystemLatencyReport
    recent_documents: list[DocumentRecord] = Field(default_factory=list)
    recent_queries: list[QueryMetric] = Field(default_factory=list)
