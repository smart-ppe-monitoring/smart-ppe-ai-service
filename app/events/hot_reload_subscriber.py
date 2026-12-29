"""Event-Driven Hot-Reload Subscriber (Redis Pub/Sub RESP2 + optional Kafka Consumer).

Lắng nghe các kênh cập nhật cấu hình nóng từ `smart-ppe-site-service` và `smart-ppe-reporting-service`:
- `ppe.catalog.updated`   -> nạp lại SafetyRuleCatalog + dynamic class aliases
- `ppe.rules.updated`     -> hot-reload có đích theo cameraId / siteId / zoneId (chỉ reset rule đổi)
- `ppe.ai_model.deployed` -> hot-reload phiên bản AI Model toàn cục

Thiết kế tối ưu:
- Redis Pub/Sub dùng RESP2 thuần thư viện chuẩn (`socket`), KHÔNG yêu cầu thêm gói `pip`.
- Tự động kết nối lại với exponential backoff (1s -> 30s) và `PING` keepalive.
- Tùy chọn bật thêm Kafka Consumer (`confluent-kafka`) khi `AI_HOT_RELOAD_KAFKA_ENABLED=true`.
- Luôn giữ HTTP polling 15s làm lớp dự phòng nếu broker tạm gián đoạn.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
import socket
import threading
import time
from typing import Any, Callable, Optional

from app import config
from app.auth import _encode_resp_command, _resolve_redis_endpoint
from app.constants import (
    KAFKA_TOPIC_AI_MODEL_DEPLOYED,
    KAFKA_TOPIC_CATALOG_UPDATED,
    KAFKA_TOPIC_RULES_UPDATED,
    REDIS_CHANNEL_AI_MODEL_DEPLOYED,
    REDIS_CHANNEL_CATALOG_UPDATED,
    REDIS_CHANNEL_RULES_UPDATED,
)

logger = logging.getLogger("hot_reload_subscriber")

CallbackFn = Callable[[dict[str, Any]], Any]


def _read_resp_line(stream) -> Optional[bytes]:
    line = stream.readline(65536)
    if not line:
        return None
    return line.rstrip(b"\r\n")


def parse_resp_value(stream) -> Any:
    """Đọc 1 giá trị RESP2 hoàn chỉnh từ buffered socket stream (simple, error, int, bulk, array)."""
    line = _read_resp_line(stream)
    if line is None:
        raise ConnectionError("Redis stream closed")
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
        return [parse_resp_value(stream) for _ in range(count)]
    return line.decode("utf-8", errors="replace")


class HotReloadSubscriber:
    """Subscriber chạy nền nhận sự kiện Redis Pub/Sub & tùy chọn Kafka cho AI Hot-Reload."""

    def __init__(
        self,
        *,
        on_catalog_updated: Optional[CallbackFn] = None,
        on_rules_updated: Optional[CallbackFn] = None,
        on_model_deployed: Optional[CallbackFn] = None,
        redis_enabled: Optional[bool] = None,
        kafka_enabled: Optional[bool] = None,
        redis_endpoint: Optional[tuple[str, int, str]] = None,
        socket_timeout_s: float = 5.0,
        worker_id: Optional[str] = None,
        sharding_active: Optional[bool] = None,
    ):
        self._on_catalog_updated = on_catalog_updated
        self._on_rules_updated = on_rules_updated
        self._on_model_deployed = on_model_deployed
        self.redis_enabled = (
            bool(redis_enabled)
            if redis_enabled is not None
            else bool(getattr(config, "REDIS_ENABLED", False) and getattr(config, "AI_HOT_RELOAD_REDIS_ENABLED", True))
        )
        self.kafka_enabled = (
            bool(kafka_enabled)
            if kafka_enabled is not None
            else bool(getattr(config, "KAFKA_ENABLED", False) and getattr(config, "AI_HOT_RELOAD_KAFKA_ENABLED", False))
        )
        self._redis_endpoint_override = redis_endpoint
        self._socket_timeout_s = max(0.5, float(socket_timeout_s))
        self.worker_id = (str(worker_id).strip() if worker_id is not None else str(getattr(config, "AI_WORKER_ID", "") or "").strip())
        if sharding_active is not None:
            self.sharding_active = bool(sharding_active)
        else:
            mode = str(getattr(config, "AI_SHARDING_MODE", "auto") or "auto").strip().lower()
            total = int(getattr(config, "AI_WORKER_TOTAL", 1) or 1)
            self.sharding_active = (mode in ("static", "redis")) or (mode == "auto" and total > 1)

        self._stop_event = threading.Event()
        self._redis_thread: Optional[threading.Thread] = None
        self._kafka_thread: Optional[threading.Thread] = None
        self._status_lock = threading.Lock()
        self._redis_connected = False
        self._kafka_connected = False
        self._events_received = 0
        self._last_event_at: Optional[str] = None
        self._last_channel: Optional[str] = None
        self._last_error: Optional[str] = None

    def resolve_kafka_group_id(self) -> str:
        base_group = getattr(config, "AI_HOT_RELOAD_KAFKA_GROUP_ID", "ppe-ai-hot-reload-group")
        if self.sharding_active and self.worker_id:
            return f"{base_group}-{self.worker_id}"
        return base_group

    def get_status(self) -> dict[str, Any]:
        with self._status_lock:
            return {
                "redis_enabled": self.redis_enabled,
                "redis_connected": self._redis_connected,
                "kafka_enabled": self.kafka_enabled,
                "kafka_connected": self._kafka_connected,
                "kafka_group_id": self.resolve_kafka_group_id(),
                "events_received": self._events_received,
                "last_event_at": self._last_event_at,
                "last_channel": self._last_channel,
                "last_error": self._last_error,
            }

    def dispatch_raw_message(self, channel: str, raw_payload: str) -> bool:
        """Parse JSON payload và định tuyến tới đúng handler; trả True nếu xử lý hợp lệ."""
        ch = str(channel or "").strip()
        try:
            parsed = json.loads(raw_payload) if isinstance(raw_payload, str) and raw_payload.strip() else {}
            if not isinstance(parsed, dict):
                parsed = {"raw": parsed}
        except Exception as exc:
            logger.debug("Ignoring malformed hot-reload payload on %s: %s", ch, exc)
            return False

        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with self._status_lock:
            self._events_received += 1
            self._last_event_at = now_iso
            self._last_channel = ch

        try:
            if ch == REDIS_CHANNEL_CATALOG_UPDATED or ch == KAFKA_TOPIC_CATALOG_UPDATED:
                if self._on_catalog_updated:
                    self._on_catalog_updated(parsed)
                return True
            if ch == REDIS_CHANNEL_RULES_UPDATED or ch == KAFKA_TOPIC_RULES_UPDATED:
                if self._on_rules_updated:
                    self._on_rules_updated(parsed)
                return True
            if ch == REDIS_CHANNEL_AI_MODEL_DEPLOYED or ch == KAFKA_TOPIC_AI_MODEL_DEPLOYED:
                if self._on_model_deployed:
                    self._on_model_deployed(parsed)
                return True
        except Exception as exc:
            with self._status_lock:
                self._last_error = f"{type(exc).__name__}: {exc}"
            logger.warning("Hot-reload handler error on channel %s: %s", ch, exc)
            return False
        return False

    def _run_redis_loop(self) -> None:
        backoff_s = 1.0
        channels = (
            REDIS_CHANNEL_RULES_UPDATED,
            REDIS_CHANNEL_CATALOG_UPDATED,
            REDIS_CHANNEL_AI_MODEL_DEPLOYED,
        )
        while not self._stop_event.is_set():
            host, port, password = (
                self._redis_endpoint_override
                if self._redis_endpoint_override is not None
                else _resolve_redis_endpoint()
            )
            sock: Optional[socket.socket] = None
            stream = None
            try:
                sock = socket.create_connection((host, port), timeout=3.0)
                sock.settimeout(self._socket_timeout_s)
                stream = sock.makefile("rb")
                if password:
                    sock.sendall(_encode_resp_command("AUTH", password))
                    auth_resp = parse_resp_value(stream)
                    if str(auth_resp).upper() != "OK":
                        raise RuntimeError("Redis AUTH rejected")

                sock.sendall(_encode_resp_command("SUBSCRIBE", *channels))
                with self._status_lock:
                    self._redis_connected = True
                    self._last_error = None
                backoff_s = 1.0
                logger.info("HotReloadSubscriber connected to Redis %s:%d (%s)", host, port, ", ".join(channels))

                last_ping_t = time.monotonic()
                while not self._stop_event.is_set():
                    try:
                        msg = parse_resp_value(stream)
                    except socket.timeout:
                        now_m = time.monotonic()
                        if now_m - last_ping_t >= 20.0:
                            sock.sendall(_encode_resp_command("PING"))
                            last_ping_t = now_m
                        continue

                    if isinstance(msg, list) and len(msg) >= 3 and str(msg[0]).lower() == "message":
                        ch = str(msg[1])
                        payload_str = str(msg[2]) if msg[2] is not None else "{}"
                        self.dispatch_raw_message(ch, payload_str)
            except Exception as exc:
                with self._status_lock:
                    self._redis_connected = False
                    if not self._stop_event.is_set():
                        self._last_error = f"Redis: {type(exc).__name__}: {exc}"
                if not self._stop_event.is_set():
                    logger.debug("Redis hot-reload connection interrupted (%s); reconnecting in %.1fs", exc, backoff_s)
                    self._stop_event.wait(backoff_s)
                    backoff_s = min(30.0, backoff_s * 2.0)
            finally:
                with self._status_lock:
                    self._redis_connected = False
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass
                if sock is not None:
                    try:
                        sock.close()
                    except Exception:
                        pass

    def _run_kafka_loop(self) -> None:
        backoff_s = 2.0
        topics = [
            KAFKA_TOPIC_RULES_UPDATED,
            KAFKA_TOPIC_CATALOG_UPDATED,
            KAFKA_TOPIC_AI_MODEL_DEPLOYED,
        ]
        while not self._stop_event.is_set():
            consumer = None
            try:
                from confluent_kafka import Consumer

                broker = getattr(config, "KAFKA_BROKER", "localhost:9092")
                group_id = self.resolve_kafka_group_id()
                conf: dict[str, Any] = {
                    "bootstrap.servers": broker,
                    "group.id": group_id,
                    "auto.offset.reset": "latest",
                    "enable.auto.commit": True,
                }
                if "[::1]" in broker or "::1" in broker:
                    conf["broker.address.family"] = "v6"
                consumer = Consumer(conf)
                consumer.subscribe(topics)
                with self._status_lock:
                    self._kafka_connected = True
                backoff_s = 2.0
                logger.info("HotReloadSubscriber Kafka consumer subscribed to %s", ", ".join(topics))

                while not self._stop_event.is_set():
                    msg = consumer.poll(0.5)
                    if msg is None:
                        continue
                    if msg.error():
                        continue
                    raw_val = msg.value()
                    if not raw_val:
                        continue
                    payload_str = raw_val.decode("utf-8", errors="replace") if isinstance(raw_val, bytes) else str(raw_val)
                    self.dispatch_raw_message(str(msg.topic()), payload_str)
            except Exception as exc:
                with self._status_lock:
                    self._kafka_connected = False
                    if not self._stop_event.is_set():
                        self._last_error = f"Kafka: {type(exc).__name__}: {exc}"
                if not self._stop_event.is_set():
                    logger.debug("Kafka hot-reload loop interrupted (%s); retrying in %.1fs", exc, backoff_s)
                    self._stop_event.wait(backoff_s)
                    backoff_s = min(30.0, backoff_s * 2.0)
            finally:
                with self._status_lock:
                    self._kafka_connected = False
                if consumer is not None:
                    try:
                        consumer.close()
                    except Exception:
                        pass

    def start(self) -> None:
        self._stop_event.clear()
        if self.redis_enabled and not (self._redis_thread and self._redis_thread.is_alive()):
            self._redis_thread = threading.Thread(
                target=self._run_redis_loop,
                name="ai-hot-reload-redis",
                daemon=True,
            )
            self._redis_thread.start()
        if self.kafka_enabled and not (self._kafka_thread and self._kafka_thread.is_alive()):
            self._kafka_thread = threading.Thread(
                target=self._run_kafka_loop,
                name="ai-hot-reload-kafka",
                daemon=True,
            )
            self._kafka_thread.start()

    def stop(self, timeout_s: float = 2.0) -> None:
        self._stop_event.set()
        if self._redis_thread and self._redis_thread.is_alive():
            self._redis_thread.join(timeout=timeout_s)
        self._redis_thread = None
        if self._kafka_thread and self._kafka_thread.is_alive():
            self._kafka_thread.join(timeout=timeout_s)
        self._kafka_thread = None
