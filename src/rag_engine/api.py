"""FastAPI application exposing secure ingestion, retrieval, generation, and audit endpoints."""

import hmac
import time
from pathlib import Path
from typing import Optional

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.security import APIKeyHeader, HTTPAuthorizationCredentials, HTTPBearer
import httpx
from pydantic import BaseModel

from rag_engine.admin import (
    DashboardOverview,
    DocumentRecord,
    QueryMetric,
    RetrievalPerformanceStats,
    SystemLatencyReport,
    SystemTracker,
    UpdatePermissionsRequest,
)
from rag_engine.config import Settings, get_settings
from rag_engine.evaluation import EvalReport, EvalRequest, RAGEvaluator
from rag_engine.generation import (
    AnswerGenerator,
    GeneratedAnswer,
    GenerationRequest,
    LLMConfigurationError,
)
from rag_engine.ingestion import DocumentIngestionPipeline, IngestionResult
from rag_engine.ingestion.extractors import ExtractionError, UnsupportedFileTypeError
from rag_engine.retrieval import RetrievalPipeline, RetrievalQuery, RetrievalResponse
from rag_engine.security import (
    AuditEvent,
    AuditLogger,
    AuthenticationError,
    AuthService,
    AuthorizationError,
    DocumentAccessPolicy,
    ExternalTransmissionBlockedError,
    Permission,
    Role,
    TokenRequest,
    TokenResponse,
    UserPrincipal,
    can_delete_document,
    enforce_permission,
)

app = FastAPI(
    title="Enterprise Document Intelligence & RAG Engine",
    version="0.1.0",
    description="Enterprise RAG engine with secure ingestion, hybrid retrieval, grounded generation, and RBAC.",
)

_cors_origins = [o.strip() for o in get_settings().cors_origins.split(",") if o.strip()]
if _cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

_bearer_scheme = HTTPBearer(auto_error=False)
_api_key_scheme = APIKeyHeader(name="X-API-Key", auto_error=False)

_pipeline_instance: Optional[DocumentIngestionPipeline] = None
_retrieval_instance: Optional[RetrievalPipeline] = None
_generator_instance: Optional[AnswerGenerator] = None
_auth_instance: Optional[AuthService] = None
_audit_instance: Optional[AuditLogger] = None
_tracker_instance: Optional[SystemTracker] = None


@app.exception_handler(ExternalTransmissionBlockedError)
def handle_private_mode_block(
    _request: Request,
    exc: ExternalTransmissionBlockedError,
) -> JSONResponse:
    """Return a clear 403 error whenever private_mode blocks an external endpoint."""
    return JSONResponse(
        status_code=status.HTTP_403_FORBIDDEN,
        content={"detail": str(exc)},
    )


def get_pipeline() -> DocumentIngestionPipeline:
    """Return a singleton DocumentIngestionPipeline instance."""
    global _pipeline_instance
    if _pipeline_instance is None:
        _pipeline_instance = DocumentIngestionPipeline()
    return _pipeline_instance


def get_retrieval_pipeline() -> RetrievalPipeline:
    """Return a singleton RetrievalPipeline sharing the ingestion store and embeddings."""
    global _retrieval_instance
    if _retrieval_instance is None:
        ingest = get_pipeline()
        _retrieval_instance = RetrievalPipeline(
            settings=ingest.settings,
            embedding_provider=ingest.embedding_provider,
            vector_store=ingest.vector_store,
        )
    return _retrieval_instance


def get_answer_generator() -> AnswerGenerator:
    """Return a singleton AnswerGenerator backed by the shared RetrievalPipeline."""
    global _generator_instance
    if _generator_instance is None:
        retrieval = get_retrieval_pipeline()
        _generator_instance = AnswerGenerator(
            retrieval_pipeline=retrieval,
            settings=retrieval.settings,
        )
    return _generator_instance


def get_evaluator() -> RAGEvaluator:
    """Return a RAGEvaluator backed by the shared retrieval and generation pipelines."""
    return RAGEvaluator(
        retrieval_pipeline=get_retrieval_pipeline(),
        answer_generator=get_answer_generator(),
    )


def get_auth_service(settings: Settings = Depends(get_settings)) -> AuthService:
    """Return a singleton AuthService, optionally seeded with demo accounts."""
    global _auth_instance
    if _auth_instance is None:
        _auth_instance = AuthService(
            secret_key=settings.auth_secret_key,
            token_ttl_minutes=settings.auth_token_ttl_minutes,
        )
        if settings.seed_demo_users:
            _auth_instance.register_user("u_admin", "admin", "admin123", Role.ADMIN, ["executive", "engineering"])
            _auth_instance.register_user("u_editor", "editor", "editor123", Role.EDITOR, ["engineering"])
            _auth_instance.register_user("u_viewer", "viewer", "viewer123", Role.VIEWER, ["general"])
            _auth_instance.register_user("u_auditor", "auditor", "auditor123", Role.AUDITOR, ["compliance"])
    return _auth_instance


def get_audit_logger(settings: Settings = Depends(get_settings)) -> AuditLogger:
    """Return a singleton AuditLogger."""
    global _audit_instance
    if _audit_instance is None:
        _audit_instance = AuditLogger(log_path=settings.audit_log_path)
    return _audit_instance


def get_system_tracker() -> SystemTracker:
    """Return a singleton SystemTracker for admin telemetry."""
    global _tracker_instance
    if _tracker_instance is None:
        _tracker_instance = SystemTracker()
    return _tracker_instance


def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer_scheme),
    api_key: Optional[str] = Depends(_api_key_scheme),
    auth_service: AuthService = Depends(get_auth_service),
    audit: AuditLogger = Depends(get_audit_logger),
    settings: Settings = Depends(get_settings),
) -> UserPrincipal:
    """Authenticate the caller via Bearer token, X-API-Key, or local dev mode."""
    if not settings.auth_enabled:
        return UserPrincipal(user_id="local-dev", username="local-dev", role=Role.ADMIN)

    if (
        settings.service_api_key
        and isinstance(api_key, str)
        and api_key
        and hmac.compare_digest(api_key, settings.service_api_key)
    ):
        return UserPrincipal(
            user_id="service-nexus-agents",
            username="nexus-agents",
            role=Role.ADMIN,
        )

    if credentials is None or not credentials.credentials:
        audit.log(
            event_type="auth.failed",
            resource="auth",
            action="verify_token",
            outcome="denied",
            details={"reason": "missing_token"},
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing bearer token.",
        )

    try:
        return auth_service.verify_token(credentials.credentials)
    except AuthenticationError as exc:
        audit.log(
            event_type="auth.failed",
            resource="auth",
            action="verify_token",
            outcome="denied",
            details={"reason": str(exc)},
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(exc),
        ) from exc


def require_permission(permission: Permission):
    """Dependency factory enforcing RBAC permission and auditing denials."""

    def _checker(
        user: UserPrincipal = Depends(get_current_user),
        audit: AuditLogger = Depends(get_audit_logger),
    ) -> UserPrincipal:
        try:
            enforce_permission(user, permission)
        except AuthorizationError as exc:
            audit.log(
                event_type="security.denied",
                resource=permission.value,
                action="rbac_check",
                outcome="denied",
                user=user,
                details={"detail": str(exc)},
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=str(exc),
            ) from exc
        return user

    return _checker


class CreateUserRequest(BaseModel):
    """Admin-only request to register a new user account."""

    user_id: str
    username: str
    password: str
    role: Role = Role.VIEWER
    groups: list[str] = []


@app.post("/api/v1/auth/users", response_model=UserPrincipal, status_code=status.HTTP_201_CREATED)
def create_user(
    request: CreateUserRequest,
    user: UserPrincipal = Depends(get_current_user),
    auth_service: AuthService = Depends(get_auth_service),
    audit: AuditLogger = Depends(get_audit_logger),
) -> UserPrincipal:
    """Register a new user account (ADMIN only)."""
    if user.role != Role.ADMIN:
        audit.log(
            event_type="security.denied",
            resource="auth/users",
            action="create_user",
            outcome="denied",
            user=user,
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only administrators can create user accounts.",
        )
    created = auth_service.register_user(
        user_id=request.user_id,
        username=request.username,
        password=request.password,
        role=request.role,
        groups=request.groups,
    )
    audit.log(
        event_type="auth.user_created",
        resource=created.user_id,
        action="create_user",
        outcome="success",
        user=user,
        details={"username": created.username, "role": created.role.value},
    )
    return created


class BatchIngestionResponse(BaseModel):
    """Response for multi-file upload requests."""

    results: list[IngestionResult]
    total_files: int
    total_vectors_stored: int


@app.get("/health")
def health_check() -> dict[str, str]:
    """Liveness check endpoint."""
    return {"status": "ok"}


@app.get("/ready")
def readiness_check(pipeline: DocumentIngestionPipeline = Depends(get_pipeline)) -> dict[str, object]:
    """Readiness check verifying vector store connectivity."""
    try:
        stats = pipeline.vector_store.collection_stats()
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Vector store unavailable: {exc}",
        ) from exc
    return {"status": "ready", "vector_store": stats}


@app.post("/api/v1/auth/token", response_model=TokenResponse)
def issue_token(
    request: TokenRequest,
    auth_service: AuthService = Depends(get_auth_service),
    audit: AuditLogger = Depends(get_audit_logger),
) -> TokenResponse:
    """Authenticate username/password and issue a signed bearer token."""
    try:
        user = auth_service.authenticate_user(request.username, request.password)
    except AuthenticationError as exc:
        audit.log(
            event_type="auth.failed",
            resource="auth/token",
            action="login",
            outcome="denied",
            details={"username": request.username},
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(exc),
        ) from exc

    token = auth_service.create_access_token(user)
    audit.log(
        event_type="auth.login",
        resource="auth/token",
        action="login",
        outcome="success",
        user=user,
    )
    return TokenResponse(
        access_token=token,
        expires_in_seconds=auth_service.token_ttl_seconds,
        user=user,
    )


def _split_csv(value: Optional[str]) -> list[str]:
    if not value:
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


@app.post(
    "/api/v1/ingest",
    response_model=BatchIngestionResponse,
    status_code=status.HTTP_201_CREATED,
)
async def ingest_documents(
    files: list[UploadFile] = File(..., description="One or more PDF, DOCX, TXT, or Markdown files"),
    force_ocr: bool = Form(False, description="Force OCR on all PDF pages"),
    visibility: str = Form("internal", description="Document visibility: public, internal, or restricted"),
    allowed_users: Optional[str] = Form(None, description="Comma-separated user IDs"),
    allowed_roles: Optional[str] = Form(None, description="Comma-separated roles"),
    allowed_groups: Optional[str] = Form(None, description="Comma-separated groups"),
    user: UserPrincipal = Depends(require_permission(Permission.DOCUMENTS_INGEST)),
    pipeline: DocumentIngestionPipeline = Depends(get_pipeline),
    audit: AuditLogger = Depends(get_audit_logger),
    tracker: SystemTracker = Depends(get_system_tracker),
    settings: Settings = Depends(get_settings),
) -> BatchIngestionResponse:
    """Upload and ingest documents with document-level access control metadata."""
    max_bytes = settings.max_file_size_mb * 1024 * 1024
    policy = DocumentAccessPolicy(
        owner_id=user.user_id,
        visibility=visibility,
        allowed_users=_split_csv(allowed_users),
        allowed_roles=[Role(r) for r in _split_csv(allowed_roles)],
        allowed_groups=_split_csv(allowed_groups),
    )
    results: list[IngestionResult] = []

    for upload in files:
        filename = upload.filename or "unnamed"
        t0 = time.perf_counter()
        content = await upload.read()
        if len(content) > max_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=f"File '{filename}' exceeds max size of {settings.max_file_size_mb} MB.",
            )
        try:
            result = pipeline.ingest_bytes(
                content=content,
                filename=filename,
                force_ocr=force_ocr,
                access_policy=policy,
            )
        except UnsupportedFileTypeError as exc:
            elapsed = (time.perf_counter() - t0) * 1000
            tracker.record_ingestion_failure(filename, str(exc), user.user_id, elapsed)
            raise HTTPException(status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, detail=str(exc)) from exc
        except (ExtractionError, ValueError) as exc:
            elapsed = (time.perf_counter() - t0) * 1000
            tracker.record_ingestion_failure(filename, str(exc), user.user_id, elapsed)
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

        elapsed = (time.perf_counter() - t0) * 1000
        tracker.record_ingestion(result=result, policy=policy, latency_ms=elapsed)

        audit.log(
            event_type="document.ingest",
            resource=result.doc_id,
            action="ingest",
            outcome="success",
            user=user,
            details={
                "filename": result.filename,
                "visibility": policy.visibility,
                "vectors_stored": result.vectors_stored,
            },
        )
        results.append(result)

    if _retrieval_instance is not None:
        _retrieval_instance.sync_bm25()

    return BatchIngestionResponse(
        results=results,
        total_files=len(results),
        total_vectors_stored=sum(r.vectors_stored for r in results),
    )


@app.delete("/api/v1/documents/{doc_id}")
def delete_document(
    doc_id: str,
    user: UserPrincipal = Depends(require_permission(Permission.DOCUMENTS_DELETE)),
    pipeline: DocumentIngestionPipeline = Depends(get_pipeline),
    audit: AuditLogger = Depends(get_audit_logger),
    tracker: SystemTracker = Depends(get_system_tracker),
) -> dict[str, str]:
    """Delete all vectors and metadata for doc_id if authorized by ownership or ADMIN role."""
    payloads = pipeline.vector_store.get_document_payloads(doc_id)
    if not can_delete_document(user, payloads):
        audit.log(
            event_type="security.denied",
            resource=doc_id,
            action="delete",
            outcome="denied",
            user=user,
            details={"reason": "not_owner_or_admin"},
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only the document owner or an admin can delete this document.",
        )

    pipeline.vector_store.delete_document(doc_id)
    if _retrieval_instance is not None:
        _retrieval_instance.bm25_index.delete_document(doc_id)
    tracker.remove_document(doc_id)

    audit.log(
        event_type="document.delete",
        resource=doc_id,
        action="delete",
        outcome="success",
        user=user,
    )
    return {"status": "deleted", "doc_id": doc_id}


@app.get("/api/v1/collections/stats")
def collection_stats(
    user: UserPrincipal = Depends(require_permission(Permission.SYSTEM_STATS)),
    pipeline: DocumentIngestionPipeline = Depends(get_pipeline),
) -> dict:
    """Return vector count and status for the active Qdrant collection."""
    return pipeline.vector_store.collection_stats()


@app.post("/api/v1/retrieve", response_model=RetrievalResponse)
def retrieve_documents(
    request: RetrievalQuery,
    user: UserPrincipal = Depends(require_permission(Permission.RETRIEVE)),
    retrieval: RetrievalPipeline = Depends(get_retrieval_pipeline),
    audit: AuditLogger = Depends(get_audit_logger),
    tracker: SystemTracker = Depends(get_system_tracker),
) -> RetrievalResponse:
    """Search ingested documents enforcing document-level permissions."""
    t0 = time.perf_counter()
    response = retrieval.query(request, user=user)
    elapsed = (time.perf_counter() - t0) * 1000
    top_score = response.results[0].score if response.results else None
    tracker.record_query(
        query=request.query,
        mode=request.mode.value,
        reranked=response.reranked,
        total_results=response.total_results,
        top_score=top_score,
        latency_ms=elapsed,
        user_id=user.user_id,
        username=user.username,
        stage="retrieval",
    )
    audit.log(
        event_type="retrieval.query",
        resource=retrieval.vector_store.collection_name,
        action=request.mode.value,
        outcome="success",
        user=user,
        details={"total_results": response.total_results, "reranked": response.reranked},
    )
    return response


@app.post("/api/v1/generate", response_model=GeneratedAnswer)
def generate_answer(
    request: GenerationRequest,
    user: UserPrincipal = Depends(require_permission(Permission.GENERATE)),
    generator: AnswerGenerator = Depends(get_answer_generator),
    audit: AuditLogger = Depends(get_audit_logger),
    tracker: SystemTracker = Depends(get_system_tracker),
) -> GeneratedAnswer:
    """Generate a grounded answer enforcing ACLs and private-mode inference rules."""
    t0 = time.perf_counter()
    try:
        answer = generator.answer_request(request, user=user)
    except ExternalTransmissionBlockedError as exc:
        audit.log(
            event_type="security.private_mode_blocked",
            resource="llm",
            action="generate",
            outcome="denied",
            user=user,
            details={"reason": str(exc)},
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=str(exc),
        ) from exc
    except LLMConfigurationError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"LLM request failed ({exc}). Ensure your local Ollama server is running and the model is pulled, or check your online LLM_API_BASE/LLM_API_KEY.",
        ) from exc

    elapsed = (time.perf_counter() - t0) * 1000
    tracker.record_query(
        query=request.query,
        mode=request.mode.value,
        reranked=request.rerank,
        total_results=answer.retrieved_chunks_count,
        top_score=None,
        latency_ms=elapsed,
        user_id=user.user_id,
        username=user.username,
        sufficient_evidence=answer.sufficient_evidence,
        stage="generation",
    )
    audit.log(
        event_type="generation.answer",
        resource="llm",
        action="generate",
        outcome="success",
        user=user,
        details={
            "sufficient_evidence": answer.sufficient_evidence,
            "citations_count": len(answer.citations),
        },
    )
    return answer


@app.get("/api/v1/audit/logs", response_model=list[AuditEvent])
def get_audit_logs(
    limit: int = 100,
    user: UserPrincipal = Depends(require_permission(Permission.AUDIT_READ)),
    audit: AuditLogger = Depends(get_audit_logger),
) -> list[AuditEvent]:
    """Return recent security and operational audit events (ADMIN or AUDITOR only)."""
    return audit.recent_events(limit=limit)


@app.get("/admin", response_class=HTMLResponse)
def admin_dashboard_ui() -> HTMLResponse:
    """Serve the Administrative Dashboard web UI."""
    html_path = Path(__file__).resolve().parent / "admin" / "dashboard.html"
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


@app.get("/api/v1/admin/overview", response_model=DashboardOverview)
def admin_overview(
    limit: int = 25,
    user: UserPrincipal = Depends(require_permission(Permission.SYSTEM_STATS)),
    pipeline: DocumentIngestionPipeline = Depends(get_pipeline),
    tracker: SystemTracker = Depends(get_system_tracker),
) -> DashboardOverview:
    """Return aggregated dashboard overview: ingestion, retrieval performance, and latency."""
    return tracker.overview(collection_stats=pipeline.vector_store.collection_stats(), limit=limit)


@app.get("/api/v1/admin/documents", response_model=list[DocumentRecord])
def admin_list_documents(
    user: UserPrincipal = Depends(require_permission(Permission.DOCUMENTS_READ)),
    tracker: SystemTracker = Depends(get_system_tracker),
) -> list[DocumentRecord]:
    """List ingested documents with status, chunk counts, and permissions."""
    return tracker.list_documents()


@app.patch("/api/v1/admin/documents/{doc_id}/permissions", response_model=DocumentRecord)
def admin_update_document_permissions(
    doc_id: str,
    request: UpdatePermissionsRequest,
    user: UserPrincipal = Depends(require_permission(Permission.DOCUMENTS_INGEST)),
    pipeline: DocumentIngestionPipeline = Depends(get_pipeline),
    tracker: SystemTracker = Depends(get_system_tracker),
    audit: AuditLogger = Depends(get_audit_logger),
) -> DocumentRecord:
    """Update document-level permissions in Qdrant, BM25, and the admin registry."""
    payloads = pipeline.vector_store.get_document_payloads(doc_id)
    if not payloads:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Document '{doc_id}' not found.")
    if not can_delete_document(user, payloads):
        audit.log(
            event_type="security.denied",
            resource=doc_id,
            action="update_permissions",
            outcome="denied",
            user=user,
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only the document owner or an admin can modify permissions.",
        )

    owner_id = payloads[0].get("owner_id") or user.user_id
    policy = request.to_policy(owner_id=owner_id)
    pipeline.vector_store.update_document_payload(doc_id, policy.to_payload_dict())
    if _retrieval_instance is not None:
        _retrieval_instance.sync_bm25()

    updated = tracker.update_permissions(doc_id, policy)
    audit.log(
        event_type="document.permissions_updated",
        resource=doc_id,
        action="update_permissions",
        outcome="success",
        user=user,
        details=policy.to_payload_dict(),
    )
    if updated is None:
        return DocumentRecord(
            doc_id=doc_id,
            filename=str(payloads[0].get("filename", doc_id)),
            file_type=str(payloads[0].get("file_type", "unknown")),
            owner_id=owner_id,
            visibility=policy.visibility,
            allowed_users=policy.allowed_users,
            allowed_roles=[r.value for r in policy.allowed_roles],
            allowed_groups=policy.allowed_groups,
        )
    return updated


@app.get("/api/v1/admin/queries", response_model=list[QueryMetric])
def admin_recent_queries(
    limit: int = 50,
    user: UserPrincipal = Depends(require_permission(Permission.SYSTEM_STATS)),
    tracker: SystemTracker = Depends(get_system_tracker),
) -> list[QueryMetric]:
    """Monitor recent retrieval and generation queries."""
    return tracker.recent_queries(limit=limit)


@app.get("/api/v1/admin/performance")
def admin_performance(
    user: UserPrincipal = Depends(require_permission(Permission.SYSTEM_STATS)),
    tracker: SystemTracker = Depends(get_system_tracker),
) -> dict[str, RetrievalPerformanceStats | SystemLatencyReport]:
    """Return retrieval performance metrics and system latency percentiles."""
    return {
        "retrieval_performance": tracker.retrieval_performance(),
        "system_latency": tracker.system_latency(),
    }


@app.post("/api/v1/evaluate", response_model=EvalReport)
def run_evaluation(
    request: EvalRequest,
    user: UserPrincipal = Depends(require_permission(Permission.SYSTEM_STATS)),
    evaluator: RAGEvaluator = Depends(get_evaluator),
    audit: AuditLogger = Depends(get_audit_logger),
) -> EvalReport:
    """Run RAGAS-style retrieval and generation evaluation across benchmark cases."""
    report = evaluator.evaluate(request, user=user)
    audit.log(
        event_type="evaluation.run",
        resource="rag_evaluator",
        action=request.mode.value,
        outcome="success",
        user=user,
        details={
            "total_cases": report.summary.total_cases,
            "mean_recall_at_k": report.summary.mean_recall_at_k,
            "mean_mrr": report.summary.mean_mrr,
            "mean_ndcg_at_k": report.summary.mean_ndcg_at_k,
        },
    )
    return report
