"""Structured JSONL audit logging for security and compliance."""

import json
import uuid
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field

from rag_engine.security.models import UserPrincipal


class AuditEvent(BaseModel):
    """Immutable audit log record."""

    event_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    event_type: str
    user_id: Optional[str] = None
    username: Optional[str] = None
    role: Optional[str] = None
    resource: str
    action: str
    outcome: str = "success"
    details: dict[str, Any] = Field(default_factory=dict)


class AuditLogger:
    """Writes structured JSONL audit events to disk and retains recent events in memory."""

    def __init__(
        self,
        log_path: Optional[str] = "./data/audit/audit.jsonl",
        max_memory_events: int = 1000,
    ) -> None:
        self.log_path = Path(log_path) if log_path else None
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._recent: deque[AuditEvent] = deque(maxlen=max_memory_events)

    def log(
        self,
        event_type: str,
        resource: str,
        action: str,
        outcome: str = "success",
        user: Optional[UserPrincipal] = None,
        details: Optional[dict[str, Any]] = None,
    ) -> AuditEvent:
        """Record an audit event in memory and append it to the JSONL log file."""
        event = AuditEvent(
            event_type=event_type,
            user_id=user.user_id if user else None,
            username=user.username if user else None,
            role=user.role.value if user else None,
            resource=resource,
            action=action,
            outcome=outcome,
            details=details or {},
        )
        self._recent.append(event)
        if self.log_path is not None:
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(event.model_dump_json() + "\n")
        return event

    def recent_events(self, limit: int = 100) -> list[AuditEvent]:
        """Return the most recent audit events, newest first."""
        items = list(self._recent)
        items.reverse()
        return items[:limit]
