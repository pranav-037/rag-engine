"""Role-Based Access Control (RBAC) policy enforcement."""

from rag_engine.security.models import Permission, Role, UserPrincipal

ROLE_PERMISSIONS: dict[Role, frozenset[Permission]] = {
    Role.ADMIN: frozenset(Permission),
    Role.EDITOR: frozenset(
        {
            Permission.DOCUMENTS_INGEST,
            Permission.DOCUMENTS_DELETE,
            Permission.DOCUMENTS_READ,
            Permission.RETRIEVE,
            Permission.GENERATE,
            Permission.SYSTEM_STATS,
        }
    ),
    Role.VIEWER: frozenset(
        {
            Permission.DOCUMENTS_READ,
            Permission.RETRIEVE,
            Permission.GENERATE,
        }
    ),
    Role.AUDITOR: frozenset(
        {
            Permission.AUDIT_READ,
            Permission.SYSTEM_STATS,
        }
    ),
}


class AuthorizationError(PermissionError):
    """Raised when a user lacks the required role permission or document ACL."""


def has_permission(user: UserPrincipal, permission: Permission) -> bool:
    """Return True if user's role grants the requested permission."""
    return permission in ROLE_PERMISSIONS.get(user.role, frozenset())


def enforce_permission(user: UserPrincipal, permission: Permission) -> None:
    """Raise AuthorizationError if user's role lacks permission."""
    if not has_permission(user, permission):
        raise AuthorizationError(
            f"Role '{user.role.value}' does not have permission '{permission.value}'."
        )
