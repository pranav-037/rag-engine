"""Document-level permission evaluation for Qdrant and BM25 retrieval."""

from typing import Any, Optional

from qdrant_client.models import FieldCondition, Filter, MatchAny, MatchValue

from rag_engine.security.models import Role, UserPrincipal


def can_access_payload(user: UserPrincipal, payload: dict[str, Any]) -> bool:
    """Return True if user is authorized to read the chunk represented by payload."""
    if user.role == Role.ADMIN:
        return True

    visibility = payload.get("visibility", "internal")
    if visibility in ("public", "internal"):
        return True

    if payload.get("owner_id") == user.user_id:
        return True
    if user.user_id in (payload.get("allowed_users") or []):
        return True
    if user.role.value in (payload.get("allowed_roles") or []):
        return True

    allowed_groups = set(payload.get("allowed_groups") or [])
    if allowed_groups and allowed_groups.intersection(user.groups):
        return True

    return False


def can_delete_document(user: UserPrincipal, payloads: list[dict[str, Any]]) -> bool:
    """Return True if user is ADMIN or owns all chunks of the document."""
    if user.role == Role.ADMIN:
        return True
    if not payloads:
        return True
    owner_ids = {p.get("owner_id") for p in payloads if p.get("owner_id")}
    return bool(owner_ids) and owner_ids == {user.user_id}


def build_access_qdrant_filter(user: UserPrincipal) -> Optional[Filter]:
    """Build a Qdrant Filter enforcing document-level ACLs for user."""
    if user.role == Role.ADMIN:
        return None

    should_conditions: list[FieldCondition] = [
        FieldCondition(key="visibility", match=MatchValue(value="public")),
        FieldCondition(key="visibility", match=MatchValue(value="internal")),
        FieldCondition(key="owner_id", match=MatchValue(value=user.user_id)),
        FieldCondition(key="allowed_users", match=MatchValue(value=user.user_id)),
        FieldCondition(key="allowed_roles", match=MatchValue(value=user.role.value)),
    ]
    if user.groups:
        should_conditions.append(
            FieldCondition(key="allowed_groups", match=MatchAny(any=user.groups))
        )

    return Filter(should=should_conditions)
