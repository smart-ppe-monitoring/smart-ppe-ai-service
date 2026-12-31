"""
Kafka publisher — đẩy sự kiện vi phạm vào topic ppe.violation.detected.
Payload phải validate qua ViolationEvent schema trước khi publish.
"""

import json
import logging
import threading
from typing import List, Optional, Tuple, Union
from confluent_kafka import Producer
from app import config
from app.constants import KAFKA_TOPIC_VIOLATION, KAFKA_PRODUCER_ID, SCHEMA_VERSION
from app.schemas.violation_event import ViolationEvent
from app.observability import (
    ai_violations_emitted_total,
    get_or_create_trace_id,
)

logger = logging.getLogger(__name__)

_producer: Producer | None = None
_producer_lock = threading.RLock()
_poll_stop_event = threading.Event()
_poll_thread: threading.Thread | None = None


def _poll_loop() -> None:
    """Periodically poll the Kafka producer so async delivery callbacks fire during idle gaps."""
    while not _poll_stop_event.wait(0.2):
        with _producer_lock:
            prod = _producer
        if prod is None:
            continue
        try:
            prod.poll(0.1)
        except Exception as exc:
            logger.debug("Kafka background poll error: %s", exc)


def _ensure_poller_started() -> None:
    global _poll_thread
    if _poll_thread is not None and _poll_thread.is_alive():
        return
    _poll_stop_event.clear()
    _poll_thread = threading.Thread(
        target=_poll_loop,
        name="kafka-producer-poller",
        daemon=True,
    )
    _poll_thread.start()


def get_producer() -> Producer:
    global _producer
    with _producer_lock:
        if _producer is None:
            broker = config.KAFKA_BROKER
            conf = {"bootstrap.servers": broker}
            if "[::1]" in broker or "::1" in broker:
                conf["broker.address.family"] = "v6"
            _producer = Producer(conf)
        _ensure_poller_started()
        return _producer


def _delivery_report(err, msg):
    if err:
        logger.error("Kafka delivery failed: %s", err)
        # SEC-09: Fallback to local SQLite offline buffer on async Kafka delivery failure
        try:
            val = msg.value() if msg else None
            if val:
                raw_envelope = json.loads(val.decode("utf-8") if isinstance(val, bytes) else str(val))
                payload_data = raw_envelope.get("payload", {})
                from app.events.offline_buffer import save_event
                event = ViolationEvent.model_validate(payload_data)
                save_event(event)
                logger.info(
                    "Kafka async delivery failure recovered: saved event for camera %s to offline buffer",
                    event.cameraCode
                )
        except Exception as fb_err:
            logger.critical("Failed to save undelivered Kafka message to offline buffer: %s", fb_err)
    else:
        logger.debug("Message delivered to %s [%s]", msg.topic(), msg.partition())


def publish_violation(event: ViolationEvent, trace_id: str | None = None) -> None:
    """
    Validate and publish a ViolationEvent to the Kafka topic.
    Raises ValueError if the event fails schema validation.
    """
    # Validate before publishing
    validated = ViolationEvent.model_validate(event.model_dump(by_alias=True))
    resolved_trace_id = get_or_create_trace_id(trace_id)

    envelope = {
        "schemaVersion": SCHEMA_VERSION,
        "topic": KAFKA_TOPIC_VIOLATION,
        "producer": KAFKA_PRODUCER_ID,
        "traceId": resolved_trace_id,
        "payload": validated.model_dump(by_alias=True),
    }
    encoded = json.dumps(envelope, ensure_ascii=False).encode("utf-8")
    partition_key = (
        validated.cameraId
        or validated.cameraCode
        or validated.siteId
        or "default"
    ).encode("utf-8")
    headers: List[Tuple[str, Optional[Union[str, bytes]]]] = [
        ("x-trace-id", resolved_trace_id.encode("utf-8")),
        ("x-request-id", resolved_trace_id.encode("utf-8")),
    ]
    try:
        with _producer_lock:
            producer = get_producer()
            producer.produce(
                topic=KAFKA_TOPIC_VIOLATION,
                key=partition_key,
                value=encoded,
                headers=headers,
                callback=_delivery_report,
            )
            producer.poll(0)
        ai_violations_emitted_total.labels(transport="kafka", status="success").inc()
    except Exception:
        ai_violations_emitted_total.labels(transport="kafka", status="error").inc()
        raise


def flush_producer(timeout: float = 5.0, *, stop_poll_thread: bool = False) -> int:
    """Flush pending messages in the producer queue and optionally stop background poller."""
    global _poll_thread
    poll_thr: threading.Thread | None = None
    with _producer_lock:
        prod = _producer
        if stop_poll_thread:
            poll_thr = _poll_thread
            _poll_stop_event.set()
            _poll_thread = None

    if stop_poll_thread and poll_thr is not None and poll_thr.is_alive():
        poll_thr.join(timeout=1.0)

    if prod is not None:
        with _producer_lock:
            remaining = prod.flush(timeout)
            prod.poll(0)
        logger.info("Kafka producer flushed. Remaining messages: %d", remaining)
        return remaining
    return 0
