"""HMAC-SHA256 token authentication and in-memory user directory."""

import base64
import hashlib
import hmac
import json
import time
from typing import Optional

from rag_engine.security.models import Role, UserPrincipal


class AuthenticationError(ValueError):
    """Raised when credentials or bearer tokens are invalid or expired."""


def hash_password(password: str, salt: str) -> str:
    """Derive a PBKDF2-HMAC-SHA256 password hash."""
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 100_000)
    return dk.hex()


class _UserRecord:
    def __init__(self, principal: UserPrincipal, salt: str, password_hash: str) -> None:
        self.principal = principal
        self.salt = salt
        self.password_hash = password_hash


class AuthService:
    """Manages user credential verification and signed bearer token issuance/validation."""

    def __init__(self, secret_key: str, token_ttl_minutes: int = 480) -> None:
        self._secret = secret_key.encode("utf-8")
        self.token_ttl_seconds = token_ttl_minutes * 60
        self._users: dict[str, _UserRecord] = {}

    def register_user(
        self,
        user_id: str,
        username: str,
        password: str,
        role: Role,
        groups: Optional[list[str]] = None,
    ) -> UserPrincipal:
        """Register a user with salted PBKDF2 password hash."""
        salt = hashlib.sha256(f"{user_id}:{username}".encode("utf-8")).hexdigest()[:16]
        pw_hash = hash_password(password, salt)
        principal = UserPrincipal(
            user_id=user_id,
            username=username,
            role=role,
            groups=groups or [],
        )
        self._users[username] = _UserRecord(principal=principal, salt=salt, password_hash=pw_hash)
        return principal

    def authenticate_user(self, username: str, password: str) -> UserPrincipal:
        """Verify username and password, returning UserPrincipal on success."""
        record = self._users.get(username)
        if record is None:
            raise AuthenticationError("Invalid username or password.")
        candidate = hash_password(password, record.salt)
        if not hmac.compare_digest(candidate, record.password_hash):
            raise AuthenticationError("Invalid username or password.")
        return record.principal

    def create_access_token(self, user: UserPrincipal) -> str:
        """Issue a signed HMAC-SHA256 bearer token for an authenticated user."""
        now = int(time.time())
        payload = {
            "sub": user.user_id,
            "username": user.username,
            "role": user.role.value,
            "groups": user.groups,
            "iat": now,
            "exp": now + self.token_ttl_seconds,
        }
        payload_b64 = base64.urlsafe_b64encode(
            json.dumps(payload, separators=(",", ":")).encode("utf-8")
        ).decode("ascii").rstrip("=")
        sig = hmac.new(self._secret, payload_b64.encode("ascii"), hashlib.sha256).hexdigest()
        return f"{payload_b64}.{sig}"

    def verify_token(self, token: str) -> UserPrincipal:
        """Validate token signature and expiration, returning UserPrincipal."""
        if "." not in token:
            raise AuthenticationError("Malformed bearer token.")
        payload_b64, sig = token.rsplit(".", 1)
        expected_sig = hmac.new(
            self._secret, payload_b64.encode("ascii"), hashlib.sha256
        ).hexdigest()
        if not hmac.compare_digest(sig, expected_sig):
            raise AuthenticationError("Invalid token signature.")

        padded = payload_b64 + "=" * (-len(payload_b64) % 4)
        try:
            data = json.loads(base64.urlsafe_b64decode(padded).decode("utf-8"))
        except Exception as exc:
            raise AuthenticationError("Corrupt token payload.") from exc

        if int(data.get("exp", 0)) < int(time.time()):
            raise AuthenticationError("Token has expired.")

        return UserPrincipal(
            user_id=str(data["sub"]),
            username=str(data["username"]),
            role=Role(data["role"]),
            groups=list(data.get("groups") or []),
        )
