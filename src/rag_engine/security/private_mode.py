"""Private mode enforcement preventing external API transmission."""

from ipaddress import ip_address
from urllib.parse import urlparse

_LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1"}


class ExternalTransmissionBlockedError(PermissionError):
    """Raised when an external network endpoint is used while private_mode=True."""


def is_loopback_url(url: str) -> bool:
    """Return True if url targets a local loopback interface."""
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if host in _LOOPBACK_HOSTS:
        return True
    try:
        return ip_address(host).is_loopback
    except ValueError:
        return False


def validate_private_endpoint(
    url: str | None,
    private_mode: bool,
    service_name: str,
) -> None:
    """Block any non-loopback endpoint when private_mode is enabled."""
    if not private_mode or not url:
        return
    if not is_loopback_url(url):
        raise ExternalTransmissionBlockedError(
            f"Private mode is enabled: external {service_name} transmission to '{url}' is blocked. "
            "Use a local/loopback model server (e.g. http://localhost:11434/v1) or embedded storage."
        )
