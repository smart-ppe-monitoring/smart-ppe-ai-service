"""Kiểm tra an toàn host/IP & redirect SSRF cho các luồng video HTTP(S)/RTSP(S)."""

from __future__ import annotations

import ipaddress
import socket
from typing import Iterable, Optional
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
_DOCKER_BRIDGE_IPV4 = ipaddress.ip_network("172.16.0.0/12")
_ULA_IPV6 = ipaddress.ip_network("fc00::/7")
_REDIRECT_STATUSES = {301, 302, 303, 307, 308}


def _parse_allowed_cidrs(
    allowed_rtsp_cidrs: Optional[Iterable[str]] = None,
) -> list[ipaddress.IPv4Network | ipaddress.IPv6Network]:
    nets: list[ipaddress.IPv4Network | ipaddress.IPv6Network] = []
    for raw in allowed_rtsp_cidrs or ():
        cidr = str(raw or "").strip()
        if not cidr:
            continue
        try:
            nets.append(ipaddress.ip_network(cidr, strict=False))
        except ValueError:
            continue
    return nets


def _is_ip_in_allowed_cidrs(
    ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address,
    allowed_nets: list[ipaddress.IPv4Network | ipaddress.IPv6Network],
) -> bool:
    if not allowed_nets:
        return False
    mapped = getattr(ip_obj, "ipv4_mapped", None)
    if mapped is not None and _is_ip_in_allowed_cidrs(mapped, allowed_nets):
        return True
    for net in allowed_nets:
        if isinstance(ip_obj, ipaddress.IPv4Address) and isinstance(net, ipaddress.IPv4Network):
            if ip_obj in net:
                return True
        elif isinstance(ip_obj, ipaddress.IPv6Address) and isinstance(net, ipaddress.IPv6Network):
            if ip_obj in net:
                return True
    return False


def _is_dangerous_ip(
    ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address,
    *,
    allow_private: bool = False,
    allow_lan_camera: bool = False,
) -> bool:
    mapped = getattr(ip_obj, "ipv4_mapped", None)
    if mapped is not None:
        return _is_dangerous_ip(
            mapped,
            allow_private=allow_private,
            allow_lan_camera=allow_lan_camera,
        )
    sixtofour = getattr(ip_obj, "sixtofour", None)
    if sixtofour is not None:
        return _is_dangerous_ip(
            sixtofour,
            allow_private=allow_private,
            allow_lan_camera=allow_lan_camera,
        )
    teredo = getattr(ip_obj, "teredo", None)
    if isinstance(teredo, tuple):
        if any(
            _is_dangerous_ip(
                t,
                allow_private=allow_private,
                allow_lan_camera=allow_lan_camera,
            )
            for t in teredo
            if t is not None
        ):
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
    if not allow_private:
        if allow_lan_camera:
            # Cho phép camera LAN (10/8, 192.168/16), nhưng luôn chặn Docker bridge 172.16/12 & ULA fc00::/7
            if isinstance(ip_obj, ipaddress.IPv4Address) and ip_obj in _DOCKER_BRIDGE_IPV4:
                return True
            if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj in _ULA_IPV6:
                return True
            if not ip_obj.is_private and not ip_obj.is_global:
                return True
        elif ip_obj.is_private or not ip_obj.is_global:
            return True
    return False


def _is_blocked_stream_host(
    hostname: str,
    allowed_rtsp_hosts: Optional[set[str]] = None,
    allowed_rtsp_cidrs: Optional[Iterable[str]] = None,
    trusted_internal_media: bool = False,
    allow_lan_camera: bool = False,
) -> bool:
    host = hostname.strip().lower().rstrip(".")
    if not host:
        return True
    if trusted_internal_media:
        if (
            host in _BLOCKED_STREAM_HOSTS
            or host.endswith(".localhost")
            or host.endswith(".internal")
        ):
            return True
        return False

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
    allowed_nets = _parse_allowed_cidrs(allowed_rtsp_cidrs)
    explicitly_allowlisted = host in normalized_allowlist

    try:
        ip_obj = ipaddress.ip_address(host)
    except ValueError:
        ip_obj = None

    if ip_obj is not None:
        allow_ip = explicitly_allowlisted or _is_ip_in_allowed_cidrs(ip_obj, allowed_nets)
        return _is_dangerous_ip(
            ip_obj,
            allow_private=allow_ip,
            allow_lan_camera=allow_lan_camera,
        )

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
        allow_ip = explicitly_allowlisted or _is_ip_in_allowed_cidrs(resolved_ip, allowed_nets)
        if _is_dangerous_ip(
            resolved_ip,
            allow_private=allow_ip,
            allow_lan_camera=allow_lan_camera,
        ):
            return True

    return False


def validate_stream_url_safety(
    url: str,
    *,
    allowed_rtsp_hosts: Optional[set[str]] = None,
    allowed_rtsp_cidrs: Optional[Iterable[str]] = None,
    trusted_internal_media: bool = False,
) -> None:
    """Xác thực URL stream RTSP(S)/HTTP(S) theo chính sách chống SSRF & DNS/CIDR allowlist."""
    try:
        parsed = urlparse((url or "").strip())
    except ValueError as exc:
        raise ValueError("URL nguồn video không hợp lệ") from exc

    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if scheme not in ("rtsp", "rtsps", "http", "https") or not host:
        raise ValueError("Scheme hoặc host nguồn video không hợp lệ")

    is_rtsp = scheme in ("rtsp", "rtsps")
    if _is_blocked_stream_host(
        host,
        allowed_rtsp_hosts=allowed_rtsp_hosts if is_rtsp else None,
        allowed_rtsp_cidrs=allowed_rtsp_cidrs if is_rtsp else None,
        trusted_internal_media=trusted_internal_media,
        allow_lan_camera=is_rtsp,
    ):
        raise ValueError("Host nguồn video bị chặn theo chính sách chống SSRF")


def _build_redirect_http_client(timeout_s: float = 4.0) -> httpx.Client:
    return httpx.Client(follow_redirects=False, timeout=timeout_s)


def resolve_safe_http_stream_redirects(
    url: str,
    allowed_rtsp_hosts: Optional[set[str]] = None,
    max_redirects: int = 5,
    timeout_s: float = 4.0,
    allowed_rtsp_cidrs: Optional[Iterable[str]] = None,
    trusted_internal_media: bool = False,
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
            if _is_blocked_stream_host(
                host,
                allowed_rtsp_hosts=None,
                allowed_rtsp_cidrs=None,
                trusted_internal_media=trusted_internal_media,
            ):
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
                    # Sau hop đầu tiên, không còn giữ miễn trừ trusted_internal_media
                    trusted_internal_media = False
            except httpx.HTTPError as exc:
                raise ValueError(f"Không thể kiểm tra chuyển hướng nguồn video: {exc}") from exc

    raise ValueError("Vượt quá số lần chuyển hướng HTTP cho phép")
