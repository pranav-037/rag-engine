"""Administrative dashboard telemetry and document management package."""

from rag_engine.admin.models import (
    DashboardOverview,
    DocumentRecord,
    IngestionSummary,
    LatencyStats,
    ModePerformance,
    QueryMetric,
    RetrievalPerformanceStats,
    SystemLatencyReport,
    UpdatePermissionsRequest,
)
from rag_engine.admin.tracker import SystemTracker, compute_latency_stats

__all__ = [
    "DashboardOverview",
    "DocumentRecord",
    "IngestionSummary",
    "LatencyStats",
    "ModePerformance",
    "QueryMetric",
    "RetrievalPerformanceStats",
    "SystemLatencyReport",
    "SystemTracker",
    "UpdatePermissionsRequest",
    "compute_latency_stats",
]
