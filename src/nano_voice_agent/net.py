"""Client peer allowlist allowing loopback and private LAN addresses by default."""

from __future__ import annotations

from collections.abc import Iterable
from ipaddress import ip_address, ip_network

_LOCAL_NETWORKS = (
    ip_network("127.0.0.0/8"),
    ip_network("::1/128"),
    ip_network("10.0.0.0/8"),
    ip_network("172.16.0.0/12"),
    ip_network("192.168.0.0/16"),
    ip_network("fc00::/7"),
    ip_network("fe80::/10"),
)


def peer_allowed(peer: str | None, allowed: Iterable[str] = ()) -> bool:
    """Return True if `peer` is loopback/LAN (when `allowed` is empty) or matches `allowed`."""
    if not peer:
        return False
    try:
        addr = ip_address(peer)
    except ValueError:
        return False
    if getattr(addr, "ipv4_mapped", None) is not None:
        addr = addr.ipv4_mapped  # type: ignore[assignment]

    explicit = [item.strip() for item in allowed if item and item.strip()]
    if not explicit:
        return any(addr in net for net in _LOCAL_NETWORKS)

    for entry in explicit:
        try:
            if "/" in entry:
                if addr in ip_network(entry, strict=False):
                    return True
            elif addr == ip_address(entry):
                return True
        except ValueError:
            continue
    return False
