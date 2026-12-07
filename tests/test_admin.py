"""Tests for the Administrative Dashboard telemetry, permission updates, and UI."""

import asyncio
import hashlib

from rag_engine.admin import SystemTracker, UpdatePermissionsRequest, compute_latency_stats
from rag_engine.api import (
    admin_dashboard_ui,
    admin_list_documents,
    admin_overview,
    admin_performance,
    admin_recent_queries,
    admin_update_document_permissions,
    ingest_documents,
    retrieve_documents,
)
from rag_engine.config import Settings
from rag_engine.ingestion import DocumentIngestionPipeline, QdrantVectorStore
from rag_engine.retrieval import RetrievalMode, RetrievalPipeline, RetrievalQuery
from rag_engine.security import AuditLogger, Role, UserPrincipal


class _FakeUpload:
    def __init__(self, filename: str, content: bytes) -> None:
        self.filename = filename
        self._content = content

    async def read(self) -> bytes:
        return self._content


class _FakeEmbedder:
    dimension = 4

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            d = hashlib.sha256(text.encode("utf-8")).digest()
            vectors.append([d[i] / 255.0 for i in range(4)])
        return vectors


def _run_coro(coro):
    try:
        while True:
            coro.send(None)
    except StopIteration as stop:
        return stop.value


def test_latency_percentile_computation():
    stats = compute_latency_stats([10.0, 20.0, 30.0, 40.0, 100.0])
    assert stats.count == 5
    assert stats.min_ms == 10.0
    assert stats.max_ms == 100.0
    assert stats.p50_ms == 30.0
    assert stats.p95_ms == 100.0
    assert stats.avg_ms == 40.0


def test_admin_dashboard_endpoints_and_permission_updates():
    store = QdrantVectorStore(collection_name="admin_test", local_path=":memory:")
    embedder = _FakeEmbedder()
    settings = Settings(chunk_size=300, chunk_overlap=30, min_chunk_size=10, private_mode=True)
    ingest = DocumentIngestionPipeline(
        settings=settings,
        embedding_provider=embedder,
        vector_store=store,
    )
    retrieval = RetrievalPipeline(
        settings=settings,
        embedding_provider=embedder,
        vector_store=store,
    )
    tracker = SystemTracker()
    audit = AuditLogger(log_path=None)
    admin = UserPrincipal(user_id="u_admin", username="admin", role=Role.ADMIN)

    _run_coro(
        ingest_documents(
            files=[_FakeUpload("policy.md", b"# Policy\nQuarterly compliance review.")],
            force_ocr=False,
            visibility="internal",
            allowed_users=None,
            allowed_roles=None,
            allowed_groups=None,
            user=admin,
            pipeline=ingest,
            audit=audit,
            tracker=tracker,
            settings=settings,
        )
    )

    docs = admin_list_documents(user=admin, tracker=tracker)
    assert len(docs) == 1
    assert docs[0].visibility == "internal"
    doc_id = docs[0].doc_id

    updated = admin_update_document_permissions(
        doc_id=doc_id,
        request=UpdatePermissionsRequest(
            visibility="restricted",
            allowed_users=["u_vip"],
            allowed_roles=[Role.ADMIN],
            allowed_groups=["compliance"],
        ),
        user=admin,
        pipeline=ingest,
        tracker=tracker,
        audit=audit,
    )
    assert updated.visibility == "restricted"
    assert updated.allowed_groups == ["compliance"]

    # Verify Qdrant payload was updated
    payloads = store.get_document_payloads(doc_id)
    assert payloads[0]["visibility"] == "restricted"
    assert payloads[0]["allowed_users"] == ["u_vip"]

    retrieve_documents(
        request=RetrievalQuery(query="compliance review", mode=RetrievalMode.HYBRID, top_k=3, rerank=False),
        user=admin,
        retrieval=retrieval,
        audit=audit,
        tracker=tracker,
    )

    overview = admin_overview(limit=10, user=admin, pipeline=ingest, tracker=tracker)
    assert overview.ingestion_summary.total_documents == 1
    assert overview.retrieval_performance.total_queries == 1
    assert overview.system_latency.ingestion.count == 1
    assert overview.system_latency.retrieval.count == 1

    queries = admin_recent_queries(limit=10, user=admin, tracker=tracker)
    assert len(queries) == 1

    perf = admin_performance(user=admin, tracker=tracker)
    assert perf["retrieval_performance"].total_queries == 1

    html_resp = admin_dashboard_ui()
    assert html_resp.status_code == 200
    assert "Enterprise RAG" in html_resp.body.decode("utf-8")
