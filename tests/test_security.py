"""Tests for authentication, RBAC, document-level ACLs, private mode, and audit logging."""

import pytest

from rag_engine.config import Settings
from rag_engine.generation.llm import OpenAICompatibleLLM
from rag_engine.ingestion import DocumentIngestionPipeline, QdrantVectorStore
from rag_engine.retrieval import RetrievalMode, RetrievalPipeline
from rag_engine.security import (
    AuditLogger,
    AuthenticationError,
    AuthService,
    AuthorizationError,
    DocumentAccessPolicy,
    ExternalTransmissionBlockedError,
    Permission,
    Role,
    UserPrincipal,
    can_delete_document,
    enforce_permission,
)


class SimpleEmbedder:
    dimension = 4

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.5, 0.5, 0.5, 0.5] for _ in texts]


def test_auth_service_token_lifecycle():
    auth = AuthService(secret_key="test-secret-key", token_ttl_minutes=60)
    user = auth.register_user(
        user_id="u1",
        username="alice",
        password="strong-password",
        role=Role.EDITOR,
        groups=["finance"],
    )

    authed = auth.authenticate_user("alice", "strong-password")
    assert authed.user_id == "u1"

    token = auth.create_access_token(authed)
    verified = auth.verify_token(token)
    assert verified.username == "alice"
    assert verified.role == Role.EDITOR
    assert verified.groups == ["finance"]

    with pytest.raises(AuthenticationError):
        auth.authenticate_user("alice", "wrong-password")

    with pytest.raises(AuthenticationError):
        auth.verify_token(token + "tampered")


def test_rbac_permissions():
    viewer = UserPrincipal(user_id="u2", username="bob", role=Role.VIEWER)
    auditor = UserPrincipal(user_id="u3", username="carol", role=Role.AUDITOR)

    enforce_permission(viewer, Permission.RETRIEVE)
    enforce_permission(viewer, Permission.GENERATE)
    with pytest.raises(AuthorizationError):
        enforce_permission(viewer, Permission.DOCUMENTS_INGEST)

    enforce_permission(auditor, Permission.AUDIT_READ)
    with pytest.raises(AuthorizationError):
        enforce_permission(auditor, Permission.RETRIEVE)


def test_document_level_permissions_in_semantic_and_bm25():
    store = QdrantVectorStore(collection_name="acl_test", local_path=":memory:")
    settings = Settings(chunk_size=300, chunk_overlap=30, min_chunk_size=10, private_mode=True)
    ingest = DocumentIngestionPipeline(
        settings=settings,
        embedding_provider=SimpleEmbedder(),
        vector_store=store,
    )

    ingest.ingest_bytes(
        content=b"# Secret Merger\nProject Apollo acquisition terms are confidential.",
        filename="apollo.md",
        doc_id="doc_apollo",
        access_policy=DocumentAccessPolicy(
            owner_id="u_alice",
            visibility="restricted",
            allowed_groups=["executive"],
        ),
    )
    ingest.ingest_bytes(
        content=b"# Public Handbook\nOffice hours are 9am to 5pm.",
        filename="handbook.md",
        doc_id="doc_public",
        access_policy=DocumentAccessPolicy(
            owner_id="u_alice",
            visibility="public",
        ),
    )

    retrieval = RetrievalPipeline(
        settings=settings,
        embedding_provider=SimpleEmbedder(),
        vector_store=store,
    )

    exec_user = UserPrincipal(user_id="u_exec", username="exec", role=Role.VIEWER, groups=["executive"])
    other_user = UserPrincipal(user_id="u_other", username="other", role=Role.VIEWER, groups=["sales"])
    admin_user = UserPrincipal(user_id="u_admin", username="admin", role=Role.ADMIN)

    for mode in (RetrievalMode.SEMANTIC, RetrievalMode.BM25, RetrievalMode.HYBRID):
        res_other = retrieval.retrieve(
            query="Project Apollo",
            mode=mode,
            top_k=5,
            rerank=False,
            user=other_user,
        )
        assert all(r.doc_id != "doc_apollo" for r in res_other.results)

        res_exec = retrieval.retrieve(
            query="Project Apollo",
            mode=mode,
            top_k=5,
            rerank=False,
            user=exec_user,
        )
        assert any(r.doc_id == "doc_apollo" for r in res_exec.results)

    assert can_delete_document(other_user, store.get_document_payloads("doc_apollo")) is False
    assert can_delete_document(admin_user, store.get_document_payloads("doc_apollo")) is True


def test_private_mode_blocks_external_transmission():
    with pytest.raises(ExternalTransmissionBlockedError):
        QdrantVectorStore(
            collection_name="remote",
            url="https://cloud.qdrant.io:6333",
            private_mode=True,
        )

    llm = OpenAICompatibleLLM(
        api_base="https://api.openai.com/v1",
        api_key="sk-fake",
        private_mode=True,
    )
    with pytest.raises(ExternalTransmissionBlockedError):
        llm.generate("sys", "user")

    # Loopback endpoints are allowed in private mode
    local_llm = OpenAICompatibleLLM(
        api_base="http://localhost:11434/v1",
        private_mode=True,
    )
    assert local_llm.api_base == "http://localhost:11434/v1"


def test_audit_logger_writes_jsonl(tmp_path):
    log_file = tmp_path / "audit.jsonl"
    logger = AuditLogger(log_path=str(log_file))
    user = UserPrincipal(user_id="u1", username="alice", role=Role.ADMIN)

    logger.log(
        event_type="document.ingest",
        resource="doc_1",
        action="ingest",
        outcome="success",
        user=user,
        details={"filename": "spec.pdf"},
    )
    events = logger.recent_events(limit=10)
    assert len(events) == 1
    assert events[0].event_type == "document.ingest"
    assert events[0].username == "alice"
    assert log_file.exists()
    assert "spec.pdf" in log_file.read_text(encoding="utf-8")
