"""Kiểm tra an toàn host/IP & redirect SSRF cho các luồng video HTTP(S)/RTSP(S)."""

from __future__ import annotations

import ipaddress
import socket
from typing import Optional
from urllib.parse import urljoin, urlparse

import httpx

_BLOCKED_STREAM_HOSTS = {
    "localhost",
    "ip6-localhost",
    "ip6-loopback",
    "metadata.google.internal",
    "metadata",
}
_CLOUD_METADATA_IPV6 = ipaddress.ip_address("fd00:ec2::254")
_ZERO_NET_IPV4 = ipaddress.ip_network("0.0.0.0/8")
_REDIRECT_STATUSES = {301, 302, 303, 307, 308}


def _is_dangerous_ip(
    ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address,
    *,
    allow_private: bool = False,
) -> bool:
    mapped = getattr(ip_obj, "ipv4_mapped", None)
    if mapped is not None:
        return _is_dangerous_ip(mapped, allow_private=allow_private)
    sixtofour = getattr(ip_obj, "sixtofour", None)
    if sixtofour is not None:
        return _is_dangerous_ip(sixtofour, allow_private=allow_private)
    teredo = getattr(ip_obj, "teredo", None)
    if isinstance(teredo, tuple):
        if any(_is_dangerous_ip(t, allow_private=allow_private) for t in teredo if t is not None):
            return True
    if isinstance(ip_obj, ipaddress.IPv4Address) and ip_obj in _ZERO_NET_IPV4:
        return True
    if ip_obj == _CLOUD_METADATA_IPV6:
        return True
    if (
        ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_unspecified
        or ip_obj.is_multicast
        or ip_obj.is_reserved
    ):
        return True
    if not allow_private and (ip_obj.is_private or not ip_obj.is_global):
        return True
    return False


def _is_blocked_stream_host(
    hostname: str,
    allowed_rtsp_hosts: Optional[set[str]] = None,
) -> bool:
    host = hostname.strip().lower().rstrip(".")
    if not host:
        return True
    if (
        host in _BLOCKED_STREAM_HOSTS
        or host.endswith(".localhost")
        or host.endswith(".internal")
        or host.endswith(".local")
    ):
        return True

    normalized_allowlist = {
        h.strip().lower().rstrip(".")
        for h in (allowed_rtsp_hosts or set())
        if h and h.strip()
    }
    explicitly_allowlisted = host in normalized_allowlist

    try:
        ip_obj = ipaddress.ip_address(host)
    except ValueError:
        ip_obj = None

    if ip_obj is not None:
        return _is_dangerous_ip(ip_obj, allow_private=explicitly_allowlisted)

    if "." not in host and not explicitly_allowlisted:
        return True

    try:
        addr_infos = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
    except OSError:
        # Fail-closed khi DNS phân giải thất bại (tránh DNS rebinding/SSRF bypass)
        return True

    if not addr_infos:
        return True

    for info in addr_infos:
        sockaddr = info[4]
        if not sockaddr:
            continue
        raw_ip = str(sockaddr[0]).split("%", 1)[0]
        try:
            resolved_ip = ipaddress.ip_address(raw_ip)
        except ValueError:
            continue
        if _is_dangerous_ip(resolved_ip, allow_private=explicitly_allowlisted):
            return True

    return False


def _build_redirect_http_client(timeout_s: float = 4.0) -> httpx.Client:
    return httpx.Client(follow_redirects=False, timeout=timeout_s)


def resolve_safe_http_stream_redirects(
    url: str,
    allowed_rtsp_hosts: Optional[set[str]] = None,
    max_redirects: int = 5,
    timeout_s: float = 4.0,
) -> str:
    """Theo dõi tối đa max_redirects bước chuyển hướng HTTP(S) và kiểm tra SSRF ở từng hop."""
    current = url
    visited: set[str] = set()
    with _build_redirect_http_client(timeout_s=timeout_s) as client:
        for _ in range(max_redirects + 1):
            parsed = urlparse(current)
            scheme = parsed.scheme.lower()
            host = (parsed.hostname or "").strip().lower().rstrip(".")
            if scheme not in ("http", "https") or not host:
                raise ValueError("URL nguồn video HTTP(S) không hợp lệ")
            if _is_blocked_stream_host(host, allowed_rtsp_hosts=allowed_rtsp_hosts):
                raise ValueError("Host nguồn video bị chặn theo chính sách chống SSRF")
            if current in visited:
                raise ValueError("Phát hiện vòng lặp chuyển hướng HTTP vô tận")
            visited.add(current)

            try:
                with client.stream("GET", current, headers={"Range": "bytes=0-0"}) as resp:
                    if resp.status_code not in _REDIRECT_STATUSES:
                        return current
                    location = resp.headers.get("location")
                    if not location:
                        return current
                    current = urljoin(current, location.strip())
            except httpx.HTTPError as exc:
                raise ValueError(f"Không thể kiểm tra chuyển hướng nguồn video: {exc}") from exc

    raise ValueError("Vượt quá số lần chuyển hướng HTTP cho phép")
