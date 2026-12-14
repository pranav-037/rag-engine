"""API handler tests for secure ingestion, retrieval, generation, and audit endpoints."""

import asyncio
import hashlib
import json

import pytest
from fastapi import HTTPException

from rag_engine.admin import SystemTracker
from rag_engine.api import (
    CreateUserRequest,
    collection_stats,
    create_user,
    delete_document,
    generate_answer,
    get_audit_logs,
    get_current_user,
    health_check,
    ingest_documents,
    issue_token,
    readiness_check,
    retrieve_documents,
)
from rag_engine.config import Settings
from rag_engine.generation import AnswerGenerator, GenerationRequest
from rag_engine.ingestion import DocumentIngestionPipeline, QdrantVectorStore
from rag_engine.ingestion.models import FileType
from rag_engine.retrieval import MetadataFilter, RetrievalMode, RetrievalPipeline, RetrievalQuery
from rag_engine.security import AuditLogger, AuthService, Role, TokenRequest, UserPrincipal


class FakeUploadFile:
    """Lightweight async UploadFile stand-in avoiding threadpool spawning in tests."""

    def __init__(self, filename: str, content: bytes) -> None:
        self.filename = filename
        self._content = content

    async def read(self) -> bytes:
        return self._content


class FakeEmbeddingProvider:
    """Fast deterministic embedding provider for API tests."""

    dimension = 8

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            vectors.append([digest[i] / 255.0 for i in range(self.dimension)])
        return vectors


class FakeRerankerProvider:
    """Deterministic reranker stub for API tests."""

    def score(self, query: str, documents: list[str]) -> list[float]:
        q_terms = set(query.lower().split())
        return [
            float(len(q_terms & set(doc.lower().split()))) / max(len(q_terms), 1)
            for doc in documents
        ]


class FakeLLMProvider:
    """Deterministic LLM stub for API tests."""

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        return json.dumps(
            {
                "sufficient_evidence": True,
                "direct_answer": "Enterprise RAG ingestion is configured [1].",
                "step_by_step_instructions": ["Upload documents to /api/v1/ingest."],
                "cited_source_ids": [1],
                "warnings": [],
            }
        )


def _build_pipelines():
    store = QdrantVectorStore(collection_name="api_test_docs", local_path=":memory:")
    embedder = FakeEmbeddingProvider()
    settings = Settings(chunk_size=300, chunk_overlap=40, min_chunk_size=10, private_mode=True)
    ingest = DocumentIngestionPipeline(
        settings=settings,
        embedding_provider=embedder,
        vector_store=store,
    )
    retrieval = RetrievalPipeline(
        settings=settings,
        embedding_provider=embedder,
        vector_store=store,
        reranker_provider=FakeRerankerProvider(),
    )
    generator = AnswerGenerator(
        retrieval_pipeline=retrieval,
        llm_provider=FakeLLMProvider(),
        settings=settings,
    )
    audit = AuditLogger(log_path=None)
    auth = AuthService(secret_key=settings.auth_secret_key)
    tracker = SystemTracker()
    return ingest, retrieval, generator, audit, auth, tracker, settings


def _run_coro(coro):
    try:
        while True:
            coro.send(None)
    except StopIteration as stop:
        return stop.value


def test_end_to_end_api_handlers():
    ingest, retrieval, generator, audit, auth, tracker, settings = _build_pipelines()
    editor = auth.register_user("u1", "editor", "pw123", Role.EDITOR)
    auditor = UserPrincipal(user_id="u2", username="auditor", role=Role.AUDITOR)

    assert health_check() == {"status": "ok"}

    token_resp = issue_token(
        request=TokenRequest(username="editor", password="pw123"),
        auth_service=auth,
        audit=audit,
    )
    assert token_resp.token_type == "bearer"
    assert auth.verify_token(token_resp.access_token).user_id == "u1"

    files = [
        FakeUploadFile("notes.txt", b"1. Overview\nEnterprise RAG ingestion."),
        FakeUploadFile("guide.md", b"# Guide\nMarkdown ingestion works."),
    ]
    ingest_resp = _run_coro(
        ingest_documents(
            files=files,
            force_ocr=False,
            visibility="internal",
            allowed_users=None,
            allowed_roles=None,
            allowed_groups=None,
            user=editor,
            pipeline=ingest,
            audit=audit,
            tracker=tracker,
            settings=settings,
        )
    )
    assert ingest_resp.total_files == 2
    assert ingest_resp.total_vectors_stored >= 2

    ret_resp = retrieve_documents(
        request=RetrievalQuery(
            query="Enterprise RAG ingestion",
            mode=RetrievalMode.HYBRID,
            top_k=3,
            rerank=True,
            filters=MetadataFilter(file_types=[FileType.TXT]),
        ),
        user=editor,
        retrieval=retrieval,
        audit=audit,
        tracker=tracker,
    )
    assert ret_resp.reranked is True
    assert ret_resp.total_results == 1
    assert ret_resp.results[0].file_type == "txt"

    gen_resp = generate_answer(
        request=GenerationRequest(query="How does ingestion work?", mode=RetrievalMode.HYBRID),
        user=editor,
        generator=generator,
        audit=audit,
        tracker=tracker,
    )
    assert gen_resp.sufficient_evidence is True
    assert len(gen_resp.citations) == 1
    assert len(gen_resp.supporting_documents) == 1

    stats = collection_stats(user=editor, pipeline=ingest)
    assert stats["points_count"] == ingest_resp.total_vectors_stored

    doc_id = ingest_resp.results[0].doc_id
    deleted = delete_document(
        doc_id=doc_id,
        user=editor,
        pipeline=ingest,
        audit=audit,
        tracker=tracker,
    )
    assert deleted == {"status": "deleted", "doc_id": doc_id}

    logs = get_audit_logs(limit=20, user=auditor, audit=audit)
    assert len(logs) >= 5

    admin = UserPrincipal(user_id="u_admin", username="admin", role=Role.ADMIN)
    new_user = create_user(
        request=CreateUserRequest(
            user_id="u_new",
            username="alice",
            password="secret",
            role=Role.VIEWER,
            groups=["sales"],
        ),
        user=admin,
        auth_service=auth,
        audit=audit,
    )
    assert new_user.username == "alice"
    assert auth.authenticate_user("alice", "secret").role == Role.VIEWER


def test_rejects_unsupported_file_type():
    ingest, _, _, audit, _, tracker, settings = _build_pipelines()
    editor = UserPrincipal(user_id="u1", username="editor", role=Role.EDITOR)
    bad_file = FakeUploadFile("image.png", b"fake-png")
    with pytest.raises(HTTPException) as exc_info:
        _run_coro(
            ingest_documents(
                files=[bad_file],
                force_ocr=False,
                visibility="internal",
                allowed_users=None,
                allowed_roles=None,
                allowed_groups=None,
                user=editor,
                pipeline=ingest,
                audit=audit,
                tracker=tracker,
                settings=settings,
            )
        )
    assert exc_info.value.status_code == 415


def test_service_api_key_authentication():
    _, _, _, audit, auth, _, _ = _build_pipelines()
    settings = Settings(auth_enabled=True, service_api_key="super-secret-service-key")

    principal = get_current_user(
        credentials=None,
        api_key="super-secret-service-key",
        auth_service=auth,
        audit=audit,
        settings=settings,
    )
    assert principal.user_id == "service-nexus-agents"
    assert principal.username == "nexus-agents"
    assert principal.role == Role.ADMIN

    with pytest.raises(HTTPException) as exc_info:
        get_current_user(
            credentials=None,
            api_key="wrong-key",
            auth_service=auth,
            audit=audit,
            settings=settings,
        )
    assert exc_info.value.status_code == 401


def test_readiness_check_returns_vector_store_stats():
    ingest, _, _, _, _, _, _ = _build_pipelines()
    result = readiness_check(pipeline=ingest)
    assert result["status"] == "ready"
    assert "vector_store" in result
