"""Phase 4: Deterministic Camera Worker Sharding & Redis Cluster Coordinator.

Hỗ trợ 3 chế độ (`AI_SHARDING_MODE`):
- `none` / `auto` (khi `AI_WORKER_TOTAL == 1`): chạy toàn bộ camera ONLINE trên 1 worker (tương thích ngược 100%).
- `static` (hoặc `auto` khi `AI_WORKER_TOTAL > 1`): phân mảnh tất định theo `AI_WORKER_ID` / `AI_WORKER_TOTAL`
  (hỗ trợ pod hostname dạng `ai-service-0`, `ai-service-1`...) bằng Rendezvous Hashing (HRW).
- `redis`: điều phối cụm động qua Redis thuần socket RESP2 (KHÔNG cần gói pip mới):
  - Sorted set `ppe:ai:workers:active` + heartbeat key `ppe:ai:workers:{worker_id}`
  - Lease lock tùy chọn `ppe:ai:camera_lease:{camera_key}` chống split-brain khi rebalance
  - Fail-closed khi mất kết nối Redis lúc khởi động hoặc mất heartbeat/lease vượt `lease_ms`:
    dừng các phiên `managed=True` (giữ nguyên phiên Test-UI `managed=False`), tuyệt đối KHÔNG
    fallback về chạy 100% camera trùng lặp.
  - Graceful deregistration (`ZREM` + `DEL` + nhả lease) khi shutdown.
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import re
import socket
import threading
import time
from typing import Any, Optional, Sequence

from app import config
from app.auth import _encode_resp_command, _resolve_redis_endpoint
from app.constants import (
    REDIS_CLUSTER_LEASE_KEY_PREFIX,
    REDIS_CLUSTER_WORKERS_ZSET,
    REDIS_CLUSTER_WORKER_KEY_PREFIX,
    SHARDING_MODE_AUTO,
    SHARDING_MODE_NONE,
    SHARDING_MODE_REDIS,
    SHARDING_MODE_STATIC,
)

logger = logging.getLogger("cluster_sharding")


class RendezvousHashAssigner:
    """Phân mảnh camera tất định bằng Highest Random Weight (Rendezvous) Hashing."""

    @staticmethod
    def score(worker_id: str, camera_key: str) -> str:
        raw = f"{worker_id}:{camera_key}".encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    @classmethod
    def pick_worker(cls, camera_key: str, workers: Sequence[str]) -> Optional[str]:
        valid = [str(w) for w in workers if str(w).strip()]
        if not valid:
            return None
        return max(valid, key=lambda w: (cls.score(w, str(camera_key)), w))

    @classmethod
    def is_owner(cls, camera_key: str, worker_id: str, workers: Sequence[str]) -> bool:
        chosen = cls.pick_worker(camera_key, workers)
        return chosen is not None and chosen == str(worker_id)

    @classmethod
    def partition(cls, camera_keys: Sequence[str], workers: Sequence[str]) -> dict[str, list[str]]:
        valid = [str(w) for w in workers if str(w).strip()]
        out: dict[str, list[str]] = {w: [] for w in valid}
        if not valid:
            return out
        for ck in camera_keys:
            chosen = cls.pick_worker(str(ck), valid)
            if chosen is not None:
                out[chosen].append(str(ck))
        return out


def _parse_resp_value(stream: Any) -> Any:
    line = stream.readline(65536)
    if not line:
        raise ConnectionError("Redis stream closed")
    line = line.rstrip(b"\r\n")
    if not line:
        return None
    prefix = line[:1]
    body = line[1:]
    if prefix == b"+":
        return body.decode("utf-8", errors="replace")
    if prefix == b"-":
        raise RuntimeError(f"Redis error: {body.decode('utf-8', errors='replace')}")
    if prefix == b":":
        return int(body)
    if prefix == b"$":
        length = int(body)
        if length < 0:
            return None
        data = stream.read(length)
        if len(data) < length:
            raise ConnectionError("Redis stream closed mid-bulk")
        crlf = stream.read(2)
        if len(crlf) < 2:
            raise ConnectionError("Redis stream closed before CRLF")
        return data.decode("utf-8", errors="replace")
    if prefix == b"*":
        count = int(body)
        if count < 0:
            return None
        return [_parse_resp_value(stream) for _ in range(count)]
    return line.decode("utf-8", errors="replace")


class _Resp2ClusterClient:
    """Client Redis RESP2 thuần stdlib socket phục vụ cluster membership & lease."""

    def __init__(
        self,
        *,
        endpoint_override: Optional[tuple[str, int, str]] = None,
        timeout_s: float = 1.5,
    ) -> None:
        self._endpoint_override = endpoint_override
        self._timeout_s = max(0.2, float(timeout_s))

    def _endpoint(self) -> tuple[str, int, str]:
        if self._endpoint_override is not None:
            return self._endpoint_override
        return _resolve_redis_endpoint()

    def run_commands(self, commands: Sequence[tuple[str, ...]]) -> list[Any]:
        host, port, password = self._endpoint()
        sock = socket.create_connection((host, port), timeout=self._timeout_s)
        sock.settimeout(self._timeout_s)
        stream = sock.makefile("rb")
        try:
            if password:
                sock.sendall(_encode_resp_command("AUTH", password))
                auth_res = _parse_resp_value(stream)
                if str(auth_res).upper() != "OK":
                    raise RuntimeError("Redis AUTH rejected")

            results: list[Any] = []
            for cmd in commands:
                sock.sendall(_encode_resp_command(*cmd))
                results.append(_parse_resp_value(stream))
            return results
        finally:
            try:
                stream.close()
            except Exception:
                pass
            try:
                sock.close()
            except Exception:
                pass

    def register_worker(self, worker_id: str, ttl_s: float) -> list[str]:
        now_ms = int(time.time() * 1000)
        ttl_sec = max(2, int(math.ceil(ttl_s)))
        expiry_ms = now_ms + (ttl_sec * 1000)
        hb_key = f"{REDIS_CLUSTER_WORKER_KEY_PREFIX}{worker_id}"
        res = self.run_commands([
            ("SET", hb_key, str(now_ms), "EX", str(ttl_sec)),
            ("ZADD", REDIS_CLUSTER_WORKERS_ZSET, str(expiry_ms), worker_id),
            ("ZREMRANGEBYSCORE", REDIS_CLUSTER_WORKERS_ZSET, "-inf", str(now_ms - 1)),
            ("ZRANGE", REDIS_CLUSTER_WORKERS_ZSET, "0", "-1"),
        ])
        members = res[-1] if isinstance(res[-1], list) else []
        return sorted({str(m) for m in members if m is not None and str(m).strip()})

    def acquire_or_renew_lease(self, camera_key: str, worker_id: str, lease_ms: int) -> bool:
        lease_key = f"{REDIS_CLUSTER_LEASE_KEY_PREFIX}{camera_key}"
        ttl_ms = max(500, int(lease_ms))
        res = self.run_commands([
            ("SET", lease_key, worker_id, "PX", str(ttl_ms), "NX"),
        ])
        if str(res[0]).upper() == "OK":
            return True

        holder_res = self.run_commands([("GET", lease_key)])
        holder = holder_res[0]
        if holder == worker_id:
            renew_res = self.run_commands([
                ("SET", lease_key, worker_id, "PX", str(ttl_ms), "XX"),
            ])
            return str(renew_res[0]).upper() == "OK"
        return False

    def release_lease(self, camera_key: str, worker_id: str) -> bool:
        lease_key = f"{REDIS_CLUSTER_LEASE_KEY_PREFIX}{camera_key}"
        holder_res = self.run_commands([("GET", lease_key)])
        if holder_res[0] == worker_id:
            self.run_commands([("DEL", lease_key)])
            return True
        return False

    def deregister_worker(self, worker_id: str, lease_keys: Sequence[str]) -> None:
        for cam_key in lease_keys:
            try:
                self.release_lease(cam_key, worker_id)
            except Exception:
                pass
        hb_key = f"{REDIS_CLUSTER_WORKER_KEY_PREFIX}{worker_id}"
        self.run_commands([
            ("ZREM", REDIS_CLUSTER_WORKERS_ZSET, worker_id),
            ("DEL", hb_key),
        ])


def _resolve_static_worker_config(
    raw_worker_id: str,
    worker_total: int,
    static_workers: Optional[Sequence[str]] = None,
) -> tuple[str, list[str]]:
    explicit_list = [str(w).strip() for w in (static_workers or ()) if str(w).strip()]
    if explicit_list:
        workers = sorted(set(explicit_list))
        wid = (raw_worker_id or "").strip() or socket.gethostname()
        if wid not in workers:
            raise ValueError(
                f"Static AI_WORKER_ID '{wid}' is not in AI_CLUSTER_STATIC_WORKERS {workers}"
            )
        return wid, workers

    workers = [str(i) for i in range(worker_total)]
    val = (raw_worker_id or "").strip()
    candidate = val if val else socket.gethostname()
    if candidate.isdigit():
        idx = int(candidate)
        slot = str(idx % worker_total if idx >= worker_total else idx)
        return slot, workers
    m = re.search(r"-(\d+)$", candidate)
    if m:
        idx = int(m.group(1))
        slot = str(idx % worker_total if idx >= worker_total else idx)
        return slot, workers
    if not val and worker_total == 1:
        return "0", workers
    raise ValueError(
        f"Invalid static AI_WORKER_ID '{val or candidate}' for AI_WORKER_TOTAL={worker_total}: "
        "expected integer index, '<name>-<ordinal>' suffix, or explicit AI_CLUSTER_STATIC_WORKERS"
    )


class WorkerClusterCoordinator:
    """Điều phối phân mảnh camera qua nhiều AI worker replica (none/static/redis)."""

    def __init__(
        self,
        *,
        mode: Optional[str] = None,
        worker_id: Optional[str] = None,
        worker_total: Optional[int] = None,
        static_workers: Optional[Sequence[str]] = None,
        heartbeat_ttl_s: Optional[float] = None,
        heartbeat_interval_s: Optional[float] = None,
        lease_enabled: Optional[bool] = None,
        redis_endpoint: Optional[tuple[str, int, str]] = None,
        redis_client: Optional[Any] = None,
    ) -> None:
        self._lock = threading.RLock()
        raw_mode = (
            mode
            if mode is not None
            else getattr(config, "AI_SHARDING_MODE", SHARDING_MODE_AUTO)
        )
        self.configured_mode = str(raw_mode or SHARDING_MODE_AUTO).strip().lower()
        self.worker_total = max(
            1,
            int(worker_total if worker_total is not None else getattr(config, "AI_WORKER_TOTAL", 1)),
        )
        self.heartbeat_ttl_s = max(
            1.0,
            float(
                heartbeat_ttl_s
                if heartbeat_ttl_s is not None
                else getattr(config, "AI_CLUSTER_HEARTBEAT_TTL_S", 15.0)
            ),
        )
        self.heartbeat_interval_s = max(
            0.2,
            float(
                heartbeat_interval_s
                if heartbeat_interval_s is not None
                else getattr(config, "AI_CLUSTER_HEARTBEAT_INTERVAL_S", 5.0)
            ),
        )
        self.lease_ms = max(1000, int(round(self.heartbeat_ttl_s * 1000.0)))
        self.lease_enabled = (
            bool(lease_enabled)
            if lease_enabled is not None
            else bool(getattr(config, "AI_CLUSTER_LEASE_ENABLED", True))
        )

        if self.configured_mode == SHARDING_MODE_AUTO:
            self.effective_mode = SHARDING_MODE_STATIC if self.worker_total > 1 else SHARDING_MODE_NONE
        elif self.configured_mode in (SHARDING_MODE_NONE, SHARDING_MODE_STATIC, SHARDING_MODE_REDIS):
            self.effective_mode = self.configured_mode
        else:
            self.effective_mode = SHARDING_MODE_NONE

        raw_wid = (
            worker_id
            if worker_id is not None
            else getattr(config, "AI_WORKER_ID", "")
        )
        resolved_static_list = (
            list(static_workers)
            if static_workers is not None
            else list(getattr(config, "AI_CLUSTER_STATIC_WORKERS", []) or [])
        )

        self._static_workers_list: list[str] = []
        if self.effective_mode == SHARDING_MODE_STATIC:
            self.worker_id, self._static_workers_list = _resolve_static_worker_config(
                str(raw_wid or ""),
                self.worker_total,
                static_workers=resolved_static_list,
            )
            self.worker_total = len(self._static_workers_list)
        elif self.effective_mode == SHARDING_MODE_REDIS:
            wid_clean = str(raw_wid or "").strip()
            self.worker_id = wid_clean if wid_clean else f"{socket.gethostname()}:{os.getpid()}"
        else:
            wid_clean = str(raw_wid or "").strip()
            self.worker_id = wid_clean if wid_clean else "0"

        self._redis = (
            redis_client
            if redis_client is not None
            else _Resp2ClusterClient(endpoint_override=redis_endpoint)
        )

        self._has_initial_membership = self.effective_mode != SHARDING_MODE_REDIS
        self._last_healthy_mono = time.monotonic() if self.effective_mode != SHARDING_MODE_REDIS else 0.0
        self._fail_closed = False
        self._last_error: Optional[str] = None
        self._held_leases: set[str] = set()
        self._hb_stop_event = threading.Event()
        self._hb_thread: Optional[threading.Thread] = None

        if self.effective_mode == SHARDING_MODE_STATIC:
            self._active_workers: list[str] = list(self._static_workers_list)
        elif self.effective_mode == SHARDING_MODE_NONE:
            self._active_workers = [self.worker_id]
        else:
            self._active_workers = []

    @property
    def is_sharding_active(self) -> bool:
        return self.effective_mode in (SHARDING_MODE_STATIC, SHARDING_MODE_REDIS)

    @property
    def fail_closed(self) -> bool:
        with self._lock:
            return self._fail_closed

    def get_active_workers(self) -> list[str]:
        with self._lock:
            return list(self._active_workers)

    def _run_heartbeat_loop(self) -> None:
        logger.info(
            "Cluster heartbeat thread started (worker=%s, interval=%.2fs, ttl=%.2fs)",
            self.worker_id,
            self.heartbeat_interval_s,
            self.heartbeat_ttl_s,
        )
        while not self._hb_stop_event.wait(self.heartbeat_interval_s):
            try:
                self.refresh_membership()
            except Exception as exc:
                logger.debug("Cluster heartbeat tick error (worker=%s): %s", self.worker_id, exc)
        logger.info("Cluster heartbeat thread stopped (worker=%s)", self.worker_id)

    def start_heartbeat(self) -> None:
        if self.effective_mode != SHARDING_MODE_REDIS:
            return
        with self._lock:
            if self._hb_thread is not None and self._hb_thread.is_alive():
                return
            self._hb_stop_event.clear()
            self._hb_thread = threading.Thread(
                target=self._run_heartbeat_loop,
                name=f"cluster-heartbeat-{self.worker_id}",
                daemon=True,
            )
            self._hb_thread.start()

    def stop_heartbeat(self, timeout_s: float = 2.0) -> None:
        self._hb_stop_event.set()
        hb_thread = self._hb_thread
        if hb_thread is not None and hb_thread.is_alive():
            hb_thread.join(timeout=max(0.1, float(timeout_s)))
        self._hb_thread = None

    def refresh_membership(self) -> bool:
        """Làm mới heartbeat và danh sách worker đang hoạt động. Trả False nếu fail-closed."""
        with self._lock:
            if self.effective_mode == SHARDING_MODE_NONE:
                self._active_workers = [self.worker_id]
                self._fail_closed = False
                self._last_error = None
                return True

            if self.effective_mode == SHARDING_MODE_STATIC:
                self._active_workers = list(self._static_workers_list)
                self._fail_closed = False
                self._last_error = None
                return True

            # redis mode
            try:
                members = self._redis.register_worker(self.worker_id, self.heartbeat_ttl_s)
                if not members:
                    members = [self.worker_id]
                self._active_workers = sorted(set(str(m) for m in members))
                self._has_initial_membership = True
                self._last_healthy_mono = time.monotonic()
                self._fail_closed = False
                self._last_error = None
                return True
            except Exception as exc:
                self._last_error = f"{type(exc).__name__}: {exc}"
                elapsed = time.monotonic() - self._last_healthy_mono if self._has_initial_membership else float("inf")
                if not self._has_initial_membership or elapsed >= (self.lease_ms / 1000.0):
                    self._fail_closed = True
                    self._active_workers = []
                    self._held_leases.clear()
                    logger.warning(
                        "Cluster coordinator entering fail-closed state (worker=%s, err=%s)",
                        self.worker_id,
                        self._last_error,
                    )
                    return False
                logger.warning(
                    "Cluster heartbeat warning (worker=%s, grace_remaining=%.1fs): %s",
                    self.worker_id,
                    max(0.0, (self.lease_ms / 1000.0) - elapsed),
                    self._last_error,
                )
                return True

    def owns_camera(self, camera_key: str, *, acquire_lease: bool = True) -> bool:
        """Kiểm tra worker hiện tại có sở hữu camera này không (và giữ lease nếu ở redis mode)."""
        key = str(camera_key or "").strip()
        if not key:
            return False

        with self._lock:
            if self.effective_mode == SHARDING_MODE_NONE:
                return True
            if self._fail_closed:
                return False
            if not self._active_workers or self.worker_id not in self._active_workers:
                return False

            is_assigned = RendezvousHashAssigner.is_owner(key, self.worker_id, self._active_workers)
            if not is_assigned:
                if self.effective_mode == SHARDING_MODE_REDIS and key in self._held_leases:
                    try:
                        self._redis.release_lease(key, self.worker_id)
                    except Exception:
                        pass
                    self._held_leases.discard(key)
                return False

            if self.effective_mode == SHARDING_MODE_REDIS and self.lease_enabled and acquire_lease:
                try:
                    ok = self._redis.acquire_or_renew_lease(key, self.worker_id, self.lease_ms)
                    if ok:
                        self._held_leases.add(key)
                        self._last_healthy_mono = time.monotonic()
                        return True
                    self._held_leases.discard(key)
                    return False
                except Exception as exc:
                    self._last_error = f"{type(exc).__name__}: {exc}"
                    elapsed = (
                        time.monotonic() - self._last_healthy_mono
                        if self._has_initial_membership
                        else float("inf")
                    )
                    if self._has_initial_membership and elapsed < (self.lease_ms / 1000.0) and key in self._held_leases:
                        # Trong cửa sổ grace của lease hiện tại, giữ quyền sở hữu cho camera đã nắm lease
                        return True
                    if elapsed >= (self.lease_ms / 1000.0):
                        self._fail_closed = True
                        self._active_workers = []
                        self._held_leases.clear()
                    return False

            return True

    def release_camera_lease(self, camera_key: str) -> None:
        key = str(camera_key or "").strip()
        if not key:
            return
        with self._lock:
            if self.effective_mode == SHARDING_MODE_REDIS and key in self._held_leases:
                try:
                    self._redis.release_lease(key, self.worker_id)
                except Exception:
                    pass
                self._held_leases.discard(key)

    def release_unowned_leases(self, owned_camera_keys: set[str]) -> None:
        with self._lock:
            if self.effective_mode != SHARDING_MODE_REDIS:
                return
            to_release = list(self._held_leases - owned_camera_keys)
            for key in to_release:
                try:
                    self._redis.release_lease(key, self.worker_id)
                except Exception:
                    pass
                self._held_leases.discard(key)

    def deregister(self) -> None:
        """Gỡ đăng ký worker khỏi cụm Redis và giải phóng toàn bộ camera lease đang giữ."""
        self.stop_heartbeat()
        with self._lock:
            leases = list(self._held_leases)
            self._held_leases.clear()
            if self.effective_mode == SHARDING_MODE_REDIS:
                try:
                    self._redis.deregister_worker(self.worker_id, leases)
                except Exception as exc:
                    logger.debug("Cluster deregister failed for %s: %s", self.worker_id, exc)
                self._active_workers = []

    def get_status(self, owned_cameras_count: Optional[int] = None) -> dict[str, Any]:
        with self._lock:
            return {
                "sharding_mode": self.effective_mode,
                "configured_mode": self.configured_mode,
                "worker_id": self.worker_id,
                "worker_total": (
                    len(self._active_workers)
                    if self.effective_mode == SHARDING_MODE_REDIS
                    else (self.worker_total if self.effective_mode == SHARDING_MODE_STATIC else 1)
                ),
                "active_workers": list(self._active_workers),
                "fail_closed": self._fail_closed,
                "lease_enabled": self.lease_enabled if self.effective_mode == SHARDING_MODE_REDIS else False,
                "held_leases_count": len(self._held_leases),
                "owned_cameras_count": (
                    int(owned_cameras_count)
                    if owned_cameras_count is not None
                    else len(self._held_leases)
                ),
                "last_error": self._last_error,
            }
