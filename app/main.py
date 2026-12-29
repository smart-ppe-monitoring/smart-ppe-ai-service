"""
Entry point — smart-ppe-ai-service.
Pipeline hoàn chỉnh:
Video/RTSP -> Detection (YOLO) -> Tracking (ByteTrack) -> Association (PPE-Person)
-> Safety Rules -> Temporal Confirmation -> Deduplication
-> Evidence Snapshot (MinIO / Local) -> Contract Schema Validation
-> Dispatch (Kafka -> HTTP Fallback -> Offline Buffer).
"""

import argparse
import asyncio
from datetime import datetime, timezone
import logging
import math
import os
import re
from pathlib import Path
import signal
import time
from typing import Optional

import cv2

from app import config
from app.constants import (
    CONTRACT_VERSION,
    LABEL_PERSON,
    LABEL_HARD_HAT,
    LABEL_SAFETY_VEST,
    VIOLATION_NO_HELMET,
    VIOLATION_NO_VEST,
    VIOLATION_RESTRICTED_AREA,
    SEVERITY_CRITICAL,
    SEVERITY_HIGH,
    SEVERITY_MEDIUM,
)
from app.clients.backend_client import fetch_system_default_rules, fetch_effective_rules, SafetyRulesConfig
from app.detection.adapter import filter_detections_by_confidence
from app.detection.detector import Detector, DetectorError, compute_inference_conf
from app.association.associator import associate
from app.rules.safety import evaluate as evaluate_safety
from app.rules.confirmation import ViolationConfirmation
from app.rules.deduplication import ViolationDeduplicator, ViolationEvent as DedupEvent
from app.evidence.snapshot import save_evidence
from app.video.video_reader import VideoReader, VideoSourceError
from app.video.visualizer import draw_detections
from app.video.scene_cut import SceneCutDetector
from app.schemas.violation_event import (
    ViolationEvent,
    Evidence,
    Detection as SchemaDetection,
    ViolationItem,
    BoundingBox,
    FrameResolution,
    EventSummary,
    EventMetadata,
)
from app.events import dispatch_event, flush_offline_buffer, flush_producer

import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
    force=True,
)
logger = logging.getLogger("smart-ppe-ai-service")


def _map_violation_type(raw_type: str) -> str:
    """Map internal violation string to contract constant."""
    t = raw_type.lower()
    if "helmet" in t:
        return VIOLATION_NO_HELMET
    if "vest" in t:
        return VIOLATION_NO_VEST
    if "restricted" in t or "area" in t:
        return VIOLATION_RESTRICTED_AREA
    return raw_type.upper()


def _build_violation_event(
    ev: DedupEvent,
    frame_w: int,
    frame_h: int,
    snapshot_url: str,
    all_detections: list,
    model_name: str,
    reference_snapshot_url: Optional[str] = None,
    event_id: Optional[str] = None,
    site_id: Optional[str] = None,
    camera_id: Optional[str] = None,
    site_code: Optional[str] = None,
    object_key: Optional[str] = None,
    reference_object_key: Optional[str] = None,
    checksum: Optional[str] = None,
    reference_checksum: Optional[str] = None,
    raw_snapshot_url: Optional[str] = None,
    raw_object_key: Optional[str] = None,
    raw_checksum: Optional[str] = None,
    cooldown_s: Optional[float] = None,
) -> ViolationEvent:
    """Build a Contract 2.1.0-PPE-STABLE compliant ViolationEvent."""
    v_type = _map_violation_type(ev.violation_type)
    if v_type == VIOLATION_RESTRICTED_AREA:
        severity = SEVERITY_CRITICAL
    elif v_type == VIOLATION_NO_HELMET:
        severity = SEVERITY_HIGH
    else:
        severity = SEVERITY_MEDIUM
    if v_type == VIOLATION_NO_HELMET:
        desc = "Không đội mũ bảo hộ lao động"
    elif v_type == VIOLATION_NO_VEST:
        desc = "Không mặc áo phản quang"
    elif v_type == VIOLATION_RESTRICTED_AREA:
        desc = "Xâm nhập khu vực nguy hiểm / vùng cấm"
    else:
        desc = f"Vi phạm an toàn lao động: {v_type}"

    # Find the target person detection
    target_person = next(
        (d for d in all_detections if d.track_id == ev.person_track_id and d.class_name == "person"),
        None
    )
    v_box = None
    if target_person:
        v_box = BoundingBox(
            x=float(target_person.bbox[0]),
            y=float(target_person.bbox[1]),
            width=float(target_person.bbox[2] - target_person.bbox[0]),
            height=float(target_person.bbox[3] - target_person.bbox[1]),
        )

    # Convert person and secondary PPE equipment detections to schema format
    schema_detections = []
    for d in all_detections:
        cls_name = getattr(d, "class_name", "")
        if cls_name == "person":
            cls_label = LABEL_PERSON
        elif cls_name in ("helmet", "hard_hat"):
            cls_label = LABEL_HARD_HAT
        elif cls_name in ("safety_vest", "vest"):
            cls_label = LABEL_SAFETY_VEST
        else:
            cls_label = cls_name.upper()

        raw_track_id = getattr(d, "track_id", None)
        track_id_val = int(raw_track_id) if raw_track_id is not None else None

        schema_detections.append(
            SchemaDetection.model_validate(
                {
                    "class": cls_label,
                    "confidence": round(float(d.confidence), 2),
                    "box": BoundingBox(
                        x=float(d.bbox[0]),
                        y=float(d.bbox[1]),
                        width=float(d.bbox[2] - d.bbox[0]),
                        height=float(d.bbox[3] - d.bbox[1]),
                    ),
                    "trackId": track_id_val,
                }
            )
        )

    v_item = ViolationItem(
        violationType=v_type,
        severity=severity,
        description=desc,
        confidence=round(float(target_person.confidence if target_person else 0.9), 2),
        box=v_box,
    )

    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
    resolved_cooldown_s = float(config.COOLDOWN_DURATION_S)
    if cooldown_s is not None:
        candidate_cooldown = float(cooldown_s)
        if math.isfinite(candidate_cooldown):
            resolved_cooldown_s = candidate_cooldown

    return ViolationEvent(
        cameraCode=ev.camera_id,
        timestamp=now_iso,
        eventId=event_id,
        siteId=site_id,
        cameraId=camera_id,
        siteCode=site_code,
        evidence=Evidence(
            snapshotUrl=snapshot_url,
            referenceSnapshotUrl=reference_snapshot_url,
            rawSnapshotUrl=raw_snapshot_url,
            clipUrl=None,
            objectKey=object_key,
            referenceObjectKey=reference_object_key,
            rawObjectKey=raw_object_key,
            checksum=checksum,
            referenceChecksum=reference_checksum,
            rawChecksum=raw_checksum,
            frameResolution=FrameResolution(width=frame_w, height=frame_h),
        ),
        detections=schema_detections,
        violations=[v_item],
        summary=EventSummary(
            totalPersons=len([d for d in schema_detections if d.classLabel == LABEL_PERSON]),
            totalViolations=1,
            highestSeverity=severity,
        ),
        metadata=EventMetadata(
            confirmedDurationMs=int(ev.duration_s * 1000),
            cooldownDurationMs=max(0, int(round(resolved_cooldown_s * 1000))),
            model=model_name,
            contractVersion=CONTRACT_VERSION,
        ),
    )


_shutdown_requested = False


def _handle_signal(sig, frame):
    global _shutdown_requested
    logger.info("Received signal %s, initiating graceful shutdown...", sig)
    _shutdown_requested = True


def register_signal_handlers():
    """Register OS signal handlers for graceful shutdown (SIGINT, SIGTERM)."""
    for sig_name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                signal.signal(sig, _handle_signal)
            except (ValueError, AttributeError, RuntimeError):
                pass


def mask_credentials(url: Optional[str]) -> str:
    """Mask user credentials in RTSP, HTTP, or other URLs to prevent credential leakage in logs."""
    if not url or not isinstance(url, str):
        return str(url) if url is not None else ""
    return re.sub(r"://([^:@/\s]+):([^/\s]+)@([^/@\s]+)", r"://\1:***@\3", url)


def run_pipeline(
    source: Optional[str] = None,
    camera_id: str = "CAM-01",
    out_dir: str = "outputs",
    show_every: int = 50,
    rules: Optional[SafetyRulesConfig] = None,
    enable_scene_cut: Optional[bool] = None,
    roi_polygons: Optional[list] = None,
    site_id: Optional[str] = None,
) -> int:
    """Run the video intelligence pipeline for a single source stream/file."""
    actual_source = source or config.DEFAULT_SOURCE
    helmet_confirmation_duration = (
        rules.helmet_confirmation_s if rules else config.CONFIRMATION_DURATION_HELMET_S
    )
    vest_confirmation_duration = (
        rules.vest_confirmation_s if rules else config.CONFIRMATION_DURATION_VEST_S
    )
    restricted_confirmation_duration = getattr(rules, "restricted_area_confirmation_s", None) if rules else None
    if restricted_confirmation_duration is None:
        # Thiếu trường -> theo thời gian xác nhận Mũ đang hiệu lực
        restricted_confirmation_duration = helmet_confirmation_duration
    cooldown_duration = rules.cooldown_s if rules else config.COOLDOWN_DURATION_S
    conf_threshold = rules.confidence if rules else config.CONFIDENCE_THRESHOLD

    effective_roi = roi_polygons
    if effective_roi is None and rules is not None:
        from app.live_sync import _extract_roi_polygons_from_config
        effective_roi = _extract_roi_polygons_from_config(
            None,
            extra_restricted_areas=getattr(rules, "restricted_areas", None),
        )

    logger.info("Initializing VideoReader for source: %s", mask_credentials(actual_source))
    try:
        reader = VideoReader(actual_source)
    except VideoSourceError as err:
        logger.error("Failed to open video source: %s", mask_credentials(str(err)))
        return 1

    try:
        infer_conf = compute_inference_conf(conf_threshold, config.PERSON_CONFIDENCE_THRESHOLD)
        detector = Detector(
            model_path=config.YOLO_MODEL_PATH,
            conf=infer_conf,
            device=config.DEVICE,
            imgsz=config.MODEL_IMGSZ,
        ).load()
    except DetectorError as err:
        logger.error("Failed to load YOLO detector: %s", err)
        reader.release()
        return 1

    logger.info("Detector loaded: %s | device=%s | conf=%.2f", detector.model_path, detector.device, detector.conf)
    if reader.size:
        logger.info("Video resolution: %dx%d | FPS: %.2f", reader.size[0], reader.size[1], reader.fps)

    writer = None
    out_path = None
    n_frames = 0
    t_detect = 0.0

    confirmation = ViolationConfirmation(
        duration_s=helmet_confirmation_duration,
        duration_map={
            VIOLATION_NO_HELMET: helmet_confirmation_duration,
            VIOLATION_NO_VEST: vest_confirmation_duration,
            VIOLATION_RESTRICTED_AREA: restricted_confirmation_duration,
        },
    )
    dedup = ViolationDeduplicator(camera_id=camera_id, cooldown_s=cooldown_duration)

    # SEC-30: Scene cut detection resets tracking & confirmation states.
    # On live RTSP streams, lighting fluctuations (welding flash, headlights, exposure adjust)
    # would trigger false resets and wipe ongoing violation confirmations.
    # Therefore, auto-enable only for offline video files, and default to disabled for live streams.
    if enable_scene_cut is None:
        enable_scene_cut = not reader.is_stream
    cut_detector = SceneCutDetector() if enable_scene_cut else None

    last_flush_t = time.time()
    stream_start_mono: Optional[float] = None

    register_signal_handlers()
    try:
        with reader:
            for num, frame in reader:
                if _shutdown_requested:
                    logger.info("Termination signal received. Exiting frame loop cleanly.")
                    break
                if cut_detector and cut_detector.check(frame):
                    logger.info("Scene cut detected at frame %d — resetting tracker and confirmation states", num)
                    detector.reset_tracker()
                    confirmation.reset()
                    dedup.on_tracker_reset()
                n_frames += 1
                t0 = time.time()
                raw_detections = detector.detect(frame)
                detections = filter_detections_by_confidence(
                    raw_detections,
                    default_conf=conf_threshold,
                    person_conf=config.PERSON_CONFIDENCE_THRESHOLD,
                )
                t_detect += time.time() - t0

                # Determine active required PPE rules based on dynamic rules configuration
                enable_helmet = getattr(rules, "enable_no_helmet", True) if rules else True
                enable_vest = getattr(rules, "enable_no_vest", True) if rules else True
                enable_restricted = getattr(rules, "enable_restricted_area", True) if rules else True

                associations = associate(detections)
                frame_h, frame_w = frame.shape[:2]
                pixel_roi = effective_roi
                if effective_roi:
                    from app.live_engine import resolve_roi_polygons_for_frame
                    pixel_roi = resolve_roi_polygons_for_frame(effective_roi, frame_w, frame_h)
                person_states = evaluate_safety(
                    detections,
                    associations,
                    frame_w,
                    frame_h,
                    enable_no_helmet=enable_helmet,
                    enable_no_vest=enable_vest,
                    roi_polygons=pixel_roi,
                    enable_restricted_area=enable_restricted,
                )

                if reader.is_stream:
                    if stream_start_mono is None:
                        stream_start_mono = time.monotonic()
                    t_frame = round(max(0.0, time.monotonic() - stream_start_mono), 3)
                else:
                    t_frame = (num - 1) / (reader.fps if reader.fps > 0 else 25.0)
                confirmed = confirmation.update(t_frame, person_states, frame=frame, detections=detections)

                # Capture clean frame before drawing visual overlays (only when confirmed candidates exist)
                raw_frame = frame.copy() if confirmed else None

                # Draw visual bboxes on output frame
                draw_detections(frame, detections, person_states=person_states, roi_polygons=pixel_roi)

                effective_site = (site_id or config.SITE_CODE).strip() or config.SITE_CODE
                is_site_uuid = bool(re.match(r"^[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$", effective_site, re.IGNORECASE))
                is_cam_uuid = bool(re.match(r"^[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$", ev_cam := camera_id, re.IGNORECASE))

                # Filter duplicates and produce final violations
                for ev in dedup.filter(confirmed, detections, t_frame):
                    logger.warning(
                        "VIOLATION CONFIRMED: camera=%s, person=#%d, type=%s, duration=%.1fs",
                        ev.camera_id, ev.person_track_id, ev.violation_type, ev.duration_s,
                    )

                    # 1. Save evidence snapshots locally (violation + reference + clean raw frame)
                    evidence_res = save_evidence(
                        frame,
                        detections,
                        ev,
                        config.EVIDENCE_DIR,
                        raw_frame=raw_frame,
                    )
                    snapshot_url = None
                    reference_snapshot_url = None
                    raw_snapshot_url = None

                    # 2. Upload to MinIO if client is ready, otherwise use local path
                    if evidence_res.status == "saved" and evidence_res.path:
                        try:
                            from app.storage.minio_client import upload_snapshot
                            with open(evidence_res.path, "rb") as f:
                                img_bytes = f.read()
                            snapshot_url = upload_snapshot(
                                image_bytes=img_bytes,
                                site_code=effective_site,
                                camera_code=ev.camera_id,
                                track_id=ev.person_track_id,
                                suffix=ev.event_id,
                            )
                            logger.info("Uploaded snapshot to MinIO: %s", snapshot_url)
                            # SEC-18: Cleanup local evidence file once successfully uploaded to MinIO
                            try:
                                Path(evidence_res.path).unlink(missing_ok=True)
                            except Exception:
                                pass
                        except Exception as m_err:
                            logger.debug("MinIO direct upload skipped (%s), using local reference: %s", m_err, evidence_res.path)

                    # 2b. Upload reference snapshot to MinIO if available
                    if evidence_res.status == "saved" and evidence_res.reference_path:
                        try:
                            from app.storage.minio_client import upload_snapshot
                            with open(evidence_res.reference_path, "rb") as f:
                                ref_bytes = f.read()
                            # SEC-27: Pass suffix='ref' to avoid S3 key collision and overwrite of violation snapshot
                            reference_snapshot_url = upload_snapshot(
                                image_bytes=ref_bytes,
                                site_code=effective_site,
                                camera_code=ev.camera_id,
                                track_id=ev.person_track_id,
                                suffix=f"{ev.event_id}_ref",
                            )
                            logger.info("Uploaded reference snapshot to MinIO: %s", reference_snapshot_url)
                            try:
                                Path(evidence_res.reference_path).unlink(missing_ok=True)
                            except Exception:
                                pass
                        except Exception as m_err:
                            logger.debug("MinIO reference upload skipped (%s), using local reference", m_err)

                    # 2c. Upload clean raw snapshot to MinIO if available (for future YOLO retraining)
                    raw_path = getattr(evidence_res, "raw_path", "")
                    if evidence_res.status == "saved" and raw_path:
                        try:
                            from app.storage.minio_client import upload_snapshot
                            with open(raw_path, "rb") as f:
                                raw_bytes = f.read()
                            raw_snapshot_url = upload_snapshot(
                                image_bytes=raw_bytes,
                                site_code=effective_site,
                                camera_code=ev.camera_id,
                                track_id=ev.person_track_id,
                                suffix=f"{ev.event_id}_raw",
                            )
                            logger.info("Uploaded raw snapshot to MinIO: %s", raw_snapshot_url)
                            try:
                                Path(raw_path).unlink(missing_ok=True)
                            except Exception:
                                pass
                        except Exception as m_err:
                            logger.debug("MinIO raw upload skipped (%s), using local reference", m_err)

                    # SEC-25: Construct valid HTTP edge gateway URL if MinIO upload failed or was skipped
                    edge_base = os.getenv("EDGE_GATEWAY_URL", f"{config.BACKEND_BASE_URL}/evidences").rstrip("/")
                    if not snapshot_url or not (str(snapshot_url).startswith("http://") or str(snapshot_url).startswith("https://")):
                        evidence_file = Path(evidence_res.path).name if evidence_res.path else f"{ev.event_id}.jpg"
                        snapshot_url = f"{edge_base}/{effective_site}/{ev.camera_id}/{evidence_file}"

                    if evidence_res.reference_path and (not reference_snapshot_url or not (str(reference_snapshot_url).startswith("http://") or str(reference_snapshot_url).startswith("https://"))):
                        ref_file = Path(evidence_res.reference_path).name
                        reference_snapshot_url = f"{edge_base}/{effective_site}/{ev.camera_id}/{ref_file}"

                    if raw_path and (not raw_snapshot_url or not (str(raw_snapshot_url).startswith("http://") or str(raw_snapshot_url).startswith("https://"))):
                        raw_file = Path(raw_path).name
                        raw_snapshot_url = f"{edge_base}/{effective_site}/{ev.camera_id}/{raw_file}"

                    # 3. Build contract-compliant event
                    model_name = Path(config.YOLO_MODEL_PATH).name
                    contract_event = _build_violation_event(
                        ev=ev,
                        frame_w=frame_w,
                        frame_h=frame_h,
                        snapshot_url=snapshot_url,
                        reference_snapshot_url=reference_snapshot_url,
                        raw_snapshot_url=raw_snapshot_url,
                        all_detections=detections,
                        model_name=model_name,
                        event_id=ev.event_id,
                        site_id=effective_site if is_site_uuid else None,
                        camera_id=ev_cam if is_cam_uuid else None,
                        site_code=None if is_site_uuid else effective_site,
                        cooldown_s=cooldown_duration,
                    )

                    # 4. Dispatch via Kafka -> HTTP fallback -> Offline Buffer
                    method = dispatch_event(contract_event)
                    logger.info("Event %s dispatched via [%s]", ev.event_id, method)

                # Periodically flush offline buffer (every 10 seconds)
                if time.time() - last_flush_t > 10.0:
                    last_flush_t = time.time()
                    flushed = flush_offline_buffer(sync=True)
                    if flushed > 0:
                        logger.info("Flushed %d pending offline events", flushed)

                # Optional output video recording
                if config.SAVE_OUTPUT_VIDEO:
                    if writer is None:
                        out_dir_path = Path(out_dir)
                        out_dir_path.mkdir(parents=True, exist_ok=True)
                        src_name = Path(str(actual_source)).stem if actual_source is not None else "stream"
                        out_path = out_dir_path / f"{src_name}_det.mp4"
                        writer = cv2.VideoWriter(
                            str(out_path),
                            getattr(cv2, "VideoWriter_fourcc")(*"mp4v"),
                            reader.fps if reader.fps > 0 else 25.0,
                            (frame_w, frame_h),
                        )
                    writer.write(frame)

                if num % show_every == 0:
                    logger.info(
                        "Processed frame %d — avg detect latency: %.1f ms/frame",
                        num, (t_detect / n_frames * 1000.0) if n_frames > 0 else 0.0,
                    )

    finally:
        if writer:
            writer.release()
            logger.info("Saved annotated video to %s (%d frames)", out_path, n_frames)
        flush_producer(timeout=2.0, stop_poll_thread=True)
        try:
            flush_offline_buffer(sync=True)
        except Exception:
            pass

    return 0


async def async_main():
    parser = argparse.ArgumentParser(description="smart-ppe-ai-service — Video Intelligence Pipeline")
    parser.add_argument("--source", default=None, help="Video source (file path, RTSP URL, or webcam index)")
    parser.add_argument("--camera-id", default=os.getenv("CAMERA_ID", "CAM-01"), help="Camera identifier code")
    parser.add_argument("--site-id", default=os.getenv("SITE_ID", config.SITE_CODE), help="Site identifier code or UUID")
    parser.add_argument("--out-dir", default="outputs", help="Directory for annotated output videos")
    parser.add_argument("--show-every", type=int, default=50, help="Log progress every N frames")
    parser.add_argument("--enable-scene-cut", dest="enable_scene_cut", action="store_true", default=None,
                        help="Enable scene cut detection (default: auto, enabled for video files, disabled on live streams)")
    parser.add_argument("--disable-scene-cut", dest="enable_scene_cut", action="store_false",
                        help="Disable scene cut detection")
    args = parser.parse_args()

    # Step 1: Dynamic safety rules retrieval from Backend (Effective rules for camera)
    logger.info("Fetching dynamic safety rules from Backend for camera=%s, site=%s...", args.camera_id, args.site_id)
    rules = await fetch_effective_rules(camera_id=args.camera_id, site_id=args.site_id)
    logger.info(
        "Effective rules: confidence=%.2f, confirmation=%.1fs, cooldown=%ds, helmet=%s, vest=%s",
        rules.confidence, rules.confirmation_s, rules.cooldown_s, rules.enable_no_helmet, rules.enable_no_vest,
    )

    # Step 2: Run pipeline
    run_pipeline(
        source=args.source,
        camera_id=args.camera_id,
        out_dir=args.out_dir,
        show_every=args.show_every,
        rules=rules,
        enable_scene_cut=args.enable_scene_cut,
        site_id=args.site_id,
    )


def main():
    register_signal_handlers()
    try:
        asyncio.run(async_main())
    except KeyboardInterrupt:
        logger.info("Pipeline stopped by user. Resources released gracefully.")
        flush_producer(timeout=2.0)
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
