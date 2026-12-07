"""Security domain models: users, roles, permissions, and document ACLs."""

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class Role(str, Enum):
    """Enterprise RBAC roles."""

    ADMIN = "admin"
    EDITOR = "editor"
    VIEWER = "viewer"
    AUDITOR = "auditor"


class Permission(str, Enum):
    """Fine-grained action permissions."""

    DOCUMENTS_INGEST = "documents:ingest"
    DOCUMENTS_DELETE = "documents:delete"
    DOCUMENTS_READ = "documents:read"
    RETRIEVE = "retrieval:query"
    GENERATE = "generation:answer"
    AUDIT_READ = "audit:read"
    SYSTEM_STATS = "system:stats"


class UserPrincipal(BaseModel):
    """Authenticated user identity and authorization attributes."""

    user_id: str
    username: str
    role: Role
    groups: list[str] = Field(default_factory=list)


class DocumentAccessPolicy(BaseModel):
    """Document-level access control list stored alongside chunk metadata."""

    owner_id: Optional[str] = None
    allowed_users: list[str] = Field(default_factory=list)
    allowed_roles: list[Role] = Field(default_factory=list)
    allowed_groups: list[str] = Field(default_factory=list)
    visibility: str = Field("internal", pattern="^(public|internal|restricted)$")

    def to_payload_dict(self) -> dict:
        """Serialize ACL fields for Qdrant chunk payloads."""
        return {
            "owner_id": self.owner_id,
            "allowed_users": list(self.allowed_users),
            "allowed_roles": [r.value for r in self.allowed_roles],
            "allowed_groups": list(self.allowed_groups),
            "visibility": self.visibility,
        }


class TokenRequest(BaseModel):
    """Username/password login payload."""

    username: str
    password: str


class TokenResponse(BaseModel):
    """Bearer token response."""

    access_token: str
    token_type: str = "bearer"
    expires_in_seconds: int
    user: UserPrincipal
