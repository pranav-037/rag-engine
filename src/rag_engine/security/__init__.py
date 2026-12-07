"""Enterprise security package: authentication, RBAC, ACLs, private mode, and audit logs."""

from rag_engine.security.audit import AuditEvent, AuditLogger
from rag_engine.security.auth import AuthService, AuthenticationError
from rag_engine.security.models import (
    DocumentAccessPolicy,
    Permission,
    Role,
    TokenRequest,
    TokenResponse,
    UserPrincipal,
)
from rag_engine.security.permissions import (
    build_access_qdrant_filter,
    can_access_payload,
    can_delete_document,
)
from rag_engine.security.private_mode import (
    ExternalTransmissionBlockedError,
    is_loopback_url,
    validate_private_endpoint,
)
from rag_engine.security.rbac import (
    AuthorizationError,
    enforce_permission,
    has_permission,
)

__all__ = [
    "AuditEvent",
    "AuditLogger",
    "AuthService",
    "AuthenticationError",
    "AuthorizationError",
    "DocumentAccessPolicy",
    "ExternalTransmissionBlockedError",
    "Permission",
    "Role",
    "TokenRequest",
    "TokenResponse",
    "UserPrincipal",
    "build_access_qdrant_filter",
    "can_access_payload",
    "can_delete_document",
    "enforce_permission",
    "has_permission",
    "is_loopback_url",
    "validate_private_endpoint",
]
