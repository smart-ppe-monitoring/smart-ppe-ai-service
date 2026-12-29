"""Phase 4 Automated Tests: Multi-Model Inference Pipeline & Camera Worker Sharding."""

from __future__ import annotations

import json
from pathlib import Path
import socket
import threading
import time
from types import SimpleNamespace
from typing import Optional
from unittest.mock import patch

from fastapi.testclient import TestClient
import numpy as np
import pytest
import torch

from app import auth as auth_mod
from app import config
from app import live_engine as le
from app import server as prod_server
from app.cluster.sharding import RendezvousHashAssigner, WorkerClusterCoordinator
from app.constants import (
    RULE_CATEGORY_BEHAVIOR,
    RULE_CATEGORY_HAZARD,
    STRATEGY_POSE_BEHAVIOR,
    STRATEGY_STANDALONE_EVENT,
    VIOLATION_FALL_DETECTED,
    VIOLATION_FIRE_SMOKE,
)
from app.detection.adapter import Detection, PERSON, filter_detections_by_confidence
from app.detection.model_registry import shared_model_registry
from app.detection.multi_model import (
    AuxiliaryModelSpec,
    MultiModelPipeline,
    parse_auxiliary_models_spec,
)
from app.events.hot_reload_subscriber import HotReloadSubscriber
from app.live_engine import LiveEngineManager, LiveStreamSession
from app.live_sync import CameraSyncManager
from app.rules.catalog import EffectiveRuleConfig
from app.rules.safety import evaluate as evaluate_safety


class _FakeBoxes:
    def __init__(self, rows: list[tuple[float, float, float, float, float, int]]) -> None:
        if rows:
            arr = np.asarray(rows, dtype=np.float32)
            self.xyxy = torch.tensor(arr[:, :4], dtype=torch.float32)
            self.conf = torch.tensor(arr[:, 4], dtype=torch.float32)
            self.cls = torch.tensor(arr[:, 5], dtype=torch.float32)
        else:
            self.xyxy = torch.zeros((0, 4), dtype=torch.float32)
            self.conf = torch.zeros((0,), dtype=torch.float32)
            self.cls = torch.zeros((0,), dtype=torch.float32)
        self.id = None

    def __len__(self) -> int:
        return int(self.xyxy.shape[0])


class _FakeKeypoints:
    def __init__(self, xy: np.ndarray, conf: np.ndarray) -> None:
        self.xy = torch.tensor(xy, dtype=torch.float32)
        self.conf = torch.tensor(conf, dtype=torch.float32)


class _MiniRedisServer:
    """In-memory RESP2 Redis server for testing WorkerClusterCoordinator & CameraSyncManager."""

    def __init__(self) -> None:
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind(("127.0.0.1", 0))
        self.port = self._sock.getsockname()[1]
        self._sock.listen(16)

        self._lock = threading.Lock()
        self.kv: dict[str, tuple[str, Optional[float]]] = {}  # key -> (val, expires_at_mono)
        self.zsets: dict[str, dict[str, float]] = {}  # key -> {member: score}
        self.accept_connections = True
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    @property
    def endpoint(self) -> tuple[str, int, str]:
        return ("127.0.0.1", self.port, "")

    def close(self) -> None:
        self._stop.set()
        try:
            self._sock.close()
        except Exception:
            pass
        self._thread.join(timeout=1.5)

    def _serve(self) -> None:
        self._sock.settimeout(0.2)
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            if not self.accept_connections:
                conn.close()
                continue
            threading.Thread(target=self._handle_conn, args=(conn,), daemon=True).start()

    def _read_cmd(self, stream) -> Optional[list[str]]:
        line = stream.readline(65536)
        if not line:
            return None
        line = line.rstrip(b"\r\n")
        if not line.startswith(b"*"):
            return None
        count = int(line[1:])
        parts: list[str] = []
        for _ in range(count):
            hdr = stream.readline(65536).rstrip(b"\r\n")
            length = int(hdr[1:])
            data = stream.read(length)
            stream.read(2)
            parts.append(data.decode("utf-8"))
        return parts

    def _prune_expired_unlocked(self, now: float) -> None:
        expired = [k for k, (_v, exp) in self.kv.items() if exp is not None and now >= exp]
        for k in expired:
            self.kv.pop(k, None)

    def _handle_conn(self, conn: socket.socket) -> None:
        stream = conn.makefile("rb")
        try:
            while not self._stop.is_set():
                parts = self._read_cmd(stream)
                if not parts:
                    break
                cmd = parts[0].upper()
                now = time.monotonic()
                with self._lock:
                    self._prune_expired_unlocked(now)
                    if cmd == "PING":
                        conn.sendall(b"+PONG\r\n")
                    elif cmd == "SET":
                        key, val = parts[1], parts[2]
                        opts = [p.upper() for p in parts[3:]]
                        ttl_s: Optional[float] = None
                        nx = "NX" in opts
                        xx = "XX" in opts
                        if "EX" in opts:
                            idx = opts.index("EX")
                            ttl_s = float(parts[3 + idx + 1])
                        elif "PX" in opts:
                            idx = opts.index("PX")
                            ttl_s = float(parts[3 + idx + 1]) / 1000.0
                        exists = key in self.kv
                        if (nx and exists) or (xx and not exists):
                            conn.sendall(b"$-1\r\n")
                        else:
                            exp = (now + ttl_s) if ttl_s is not None else None
                            self.kv[key] = (val, exp)
                            conn.sendall(b"+OK\r\n")
                    elif cmd == "GET":
                        item = self.kv.get(parts[1])
                        if item is None:
                            conn.sendall(b"$-1\r\n")
                        else:
                            raw = item[0].encode("utf-8")
                            conn.sendall(f"${len(raw)}\r\n".encode("ascii") + raw + b"\r\n")
                    elif cmd == "DEL":
                        removed = 1 if self.kv.pop(parts[1], None) is not None else 0
                        conn.sendall(f":{removed}\r\n".encode("ascii"))
                    elif cmd == "ZADD":
                        z = self.zsets.setdefault(parts[1], {})
                        score = float(parts[2])
                        member = parts[3]
                        added = 0 if member in z else 1
                        z[member] = score
                        conn.sendall(f":{added}\r\n".encode("ascii"))
                    elif cmd == "ZREMRANGEBYSCORE":
                        z = self.zsets.get(parts[1], {})
                        lo = float("-inf") if parts[2] == "-inf" else float(parts[2])
                        hi = float("inf") if parts[3] == "+inf" else float(parts[3])
                        victims = [m for m, sc in z.items() if lo <= sc <= hi]
                        for m in victims:
                            z.pop(m, None)
                        conn.sendall(f":{len(victims)}\r\n".encode("ascii"))
                    elif cmd == "ZRANGE":
                        z = self.zsets.get(parts[1], {})
                        members = [m for m, _sc in sorted(z.items(), key=lambda kv: (kv[1], kv[0]))]
                        chunks = [f"*{len(members)}\r\n".encode("ascii")]
                        for m in members:
                            raw = m.encode("utf-8")
                            chunks.append(f"${len(raw)}\r\n".encode("ascii") + raw + b"\r\n")
                        conn.sendall(b"".join(chunks))
                    elif cmd == "ZREM":
                        z = self.zsets.get(parts[1], {})
                        removed = 1 if z.pop(parts[2], None) is not None else 0
                        conn.sendall(f":{removed}\r\n".encode("ascii"))
                    else:
                        conn.sendall(b"-ERR unsupported\r\n")
        except Exception:
            pass
        finally:
            try:
                stream.close()
            except Exception:
                pass
            conn.close()


@pytest.fixture(autouse=True)
def _reset_shared_state():
    shared_model_registry.clear()
    yield
    shared_model_registry.clear()
    le.live_engine_manager.stop_all()


# ──────────────────────────────────────────────────────────────────────────────
# 1. Multi-Model Pipeline & Pose Keypoint Enrichment Tests
# ──────────────────────────────────────────────────────────────────────────────


def test_multi_model_single_model_backward_compatibility():
    seen_frames = []

    class _Primary:
        device = "cpu"
        imgsz = 640

        def detect(self, frame):
            seen_frames.append(id(frame))
            return [Detection("person", 0.92, (10, 10, 100, 220), track_id=1)]

    frame = np.zeros((320, 320, 3), dtype=np.uint8)
    pipe = MultiModelPipeline(primary_detector=_Primary(), aux_specs=[])
    out = pipe.run(frame)
    assert seen_frames == [id(frame)]
    assert len(out) == 1
    assert out[0].class_name == PERSON
    assert out[0].track_id == 1


def test_multi_model_pose_enriches_primary_person_without_duplication_and_triggers_fall(tmp_path: Path):
    """Auxiliary pose model runs on same frame, enriches IoU>=0.25 primary person, NEVER duplicates person."""
    pose_pt = tmp_path / "yolov8n-pose.pt"
    pose_pt.write_bytes(b"pose-weights")
    hazard_pt = tmp_path / "hazard.pt"
    hazard_pt.write_bytes(b"hazard-weights")

    seen_frame_ids: list[int] = []

    class _FakePoseYOLO:
        def predict(self, frame, **_kwargs):
            seen_frame_ids.append(id(frame))
            # Pose person overlaps primary person (50, 120, 250, 230) with horizontal torso keypoints
            # Left/right shoulders around (70, 170), left/right hips around (210, 175) -> ~88° horizontal!
            kp_xy = np.zeros((1, 17, 2), dtype=np.float32)
            kp_conf = np.zeros((1, 17), dtype=np.float32)
            kp_xy[0, 5] = [70.0, 168.0]
            kp_xy[0, 6] = [72.0, 172.0]
            kp_xy[0, 11] = [210.0, 173.0]
            kp_xy[0, 12] = [212.0, 176.0]
            kp_conf[0, [5, 6, 11, 12]] = 0.95
            return [
                SimpleNamespace(
                    names={0: "person"},
                    boxes=_FakeBoxes([(52.0, 122.0, 248.0, 228.0, 0.88, 0)]),
                    keypoints=_FakeKeypoints(kp_xy, kp_conf),
                )
            ]

    class _FakeHazardYOLO:
        def predict(self, frame, **_kwargs):
            seen_frame_ids.append(id(frame))
            # Emits a duplicate 'person' (must be ignored) + a 'fire' at conf=0.45 (must NOT be dropped by 0.80 PPE default)
            return [
                SimpleNamespace(
                    names={0: "person", 1: "fire"},
                    boxes=_FakeBoxes([
                        (50.0, 120.0, 250.0, 230.0, 0.90, 0),
                        (400.0, 100.0, 480.0, 190.0, 0.45, 1),
                    ]),
                )
            ]

    class _Primary:
        device = "cpu"
        imgsz = 640

        def detect(self, frame):
            seen_frame_ids.append(id(frame))
            return [
                Detection("person", 0.94, (50, 120, 250, 230), track_id=1),
                Detection("helmet", 0.91, (60, 122, 100, 155), track_id=None),
            ]

    # Pre-seed shared_model_registry with fake pose and hazard models
    shared_model_registry.acquire(str(pose_pt), device="cpu", task="pose", loader=lambda *_: _FakePoseYOLO())
    shared_model_registry.acquire(str(hazard_pt), device="cpu", task="detect", loader=lambda *_: _FakeHazardYOLO())

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    specs = [
        AuxiliaryModelSpec(model_path=str(pose_pt), task="pose", model_id="pose-v1", conf=0.40),
        AuxiliaryModelSpec(
            model_path=str(hazard_pt),
            task="detect",
            model_id="hazard-v1",
            conf=0.35,
            class_aliases={"fire": "fire"},
            track=True,
        ),
    ]
    rules = [
        EffectiveRuleConfig(
            code=VIOLATION_FALL_DETECTED,
            category=RULE_CATEGORY_BEHAVIOR,
            display_name_vi="Té ngã",
            display_name_en="Fall",
            color_hex="#EF4444",
            ai_strategy_type=STRATEGY_POSE_BEHAVIOR,
            min_confidence=0.40,
            enabled=True,
        ),
        EffectiveRuleConfig(
            code=VIOLATION_FIRE_SMOKE,
            category=RULE_CATEGORY_HAZARD,
            display_name_vi="Cháy nổ",
            display_name_en="Fire",
            color_hex="#EF4444",
            ai_strategy_type=STRATEGY_STANDALONE_EVENT,
            ai_rule_metadata={"targetClass": "fire"},
            min_confidence=0.35,
            enabled=True,
        ),
    ]

    pipe = MultiModelPipeline(primary_detector=_Primary(), aux_specs=specs, camera_id="CAM-MULTI")
    pipe.load()
    try:
        merged = pipe.run(frame, primary_conf=0.80, active_rules=rules)
        # All 3 models ran on the exact same decoded frame object
        assert seen_frame_ids == [id(frame), id(frame), id(frame)]

        persons = [d for d in merged if d.class_name == PERSON]
        assert len(persons) == 1, "Auxiliary pose/hazard models MUST NOT duplicate person detections"
        assert "pose" in persons[0].extra
        assert persons[0].extra["pose"]["torso_angle_deg"] >= 80.0
        assert persons[0].extra["pose"]["is_horizontal"] is True

        fires = [d for d in merged if d.class_name == "fire"]
        assert len(fires) == 1
        assert fires[0].track_id is not None and fires[0].track_id >= 1_000_000

        # Filtering with primary PPE default_conf=0.80 must STILL keep 'fire' (conf=0.45 >= aux_min_conf=0.35)
        filtered = filter_detections_by_confidence(merged, default_conf=0.80, person_conf=0.50)
        assert any(d.class_name == "fire" for d in filtered)

        # Safety evaluation triggers BOTH pose-keypoint FALL_DETECTED and standalone FIRE_SMOKE
        from app.association.associator import associate
        assocs = associate(filtered)
        states = evaluate_safety(filtered, assocs, 640, 480, rule_configs=rules)
        all_violations = {v for st in states for v in st.violations}
        assert VIOLATION_FALL_DETECTED in all_violations
        assert VIOLATION_FIRE_SMOKE in all_violations
        person_state = next(st for st in states if st.person_track_id == 1)
        assert person_state.violation_details[VIOLATION_FALL_DETECTED].extra["mode"] == "pose_keypoints"
    finally:
        pipe.close()


def test_parse_auxiliary_models_spec_blocks_traversal(tmp_path: Path):
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    ok_pt = models_dir / "pose.pt"
    ok_pt.write_bytes(b"ok")

    raw = json.dumps([
        {"modelPath": "models/pose.pt", "task": "pose", "conf": 0.45},
        {"modelPath": "../../etc/evil.pt", "task": "detect"},
        {"modelPath": "https://evil.com/x.pt", "task": "detect"},
    ])
    parsed = parse_auxiliary_models_spec(raw, models_dir=models_dir)
    assert len(parsed) == 1
    assert Path(parsed[0].model_path).resolve() == ok_pt.resolve()
    assert parsed[0].task == "pose"
    assert parsed[0].conf == 0.45


# ──────────────────────────────────────────────────────────────────────────────
# 2. Camera Worker Sharding, Rebalance, Fail-Closed Redis & Hot-Reload Group Tests
# ──────────────────────────────────────────────────────────────────────────────


def test_rendezvous_hash_static_sharding_zero_overlap_and_statefulset_ordinal():
    cameras = [f"CAM-{i:03d}" for i in range(24)]
    workers = ["0", "1", "2"]
    partitions = RendezvousHashAssigner.partition(cameras, workers)
    assigned_all = [cam for cams in partitions.values() for cam in cams]

    assert len(assigned_all) == len(cameras)
    assert len(set(assigned_all)) == len(cameras)
    for w in workers:
        assert len(partitions[w]) > 0

    # StatefulSet hostname ordinal parsing ("ai-service-1" -> worker_id "1")
    coord = WorkerClusterCoordinator(mode="static", worker_id="ai-service-1", worker_total=3)
    assert coord.effective_mode == "static"
    assert coord.worker_id == "1"
    owned_by_1 = [c for c in cameras if coord.owns_camera(c)]
    assert set(owned_by_1) == set(partitions["1"])


def test_redis_cluster_sharding_two_workers_zero_overlap_rebalance_and_deregister():
    redis_srv = _MiniRedisServer()
    try:
        cameras = [
            {
                "id": f"0199a001-0000-7000-8000-0000000000{i:02d}",
                "siteId": "0199a001-0000-7000-8000-0000000000aa",
                "code": f"CAM-{i:02d}",
                "streamUrl": f"rtsp://admin:pass@10.0.0.{10 + i}:554/live",
                "status": "ONLINE",
                "config": {"enabled": True, "captureFps": 10},
            }
            for i in range(1, 11)
        ]

        mgr_0 = LiveEngineManager(max_sessions=16)
        mgr_1 = LiveEngineManager(max_sessions=16)
        coord_0 = WorkerClusterCoordinator(
            mode="redis",
            worker_id="worker-0",
            heartbeat_ttl_s=10.0,
            redis_endpoint=redis_srv.endpoint,
        )
        coord_1 = WorkerClusterCoordinator(
            mode="redis",
            worker_id="worker-1",
            heartbeat_ttl_s=10.0,
            redis_endpoint=redis_srv.endpoint,
        )
        sync_0 = CameraSyncManager(
            manager=mgr_0,
            enable_reporting_sync=False,
            cluster_coordinator=coord_0,
        )
        sync_1 = CameraSyncManager(
            manager=mgr_1,
            enable_reporting_sync=False,
            cluster_coordinator=coord_1,
        )

        # Keep an unmanaged Test-UI session on worker-0; rebalance MUST preserve it
        with patch("app.live_engine.VideoReader"), patch("app.live_engine.Detector"):
            mgr_0.start_session(camera_id="TEST-UI-CAM", source="0", managed=False)

        with patch("app.live_sync.fetch_dynamic_live_max_sessions_sync", return_value=None), \
             patch("app.live_sync.fetch_internal_active_streams_sync", return_value=cameras), \
             patch("app.live_sync.fetch_effective_rules_sync", return_value=None), \
             patch("app.live_engine.VideoReader"), \
             patch("app.live_engine.Detector"):
            # Initial registration of both workers before camera sync
            assert coord_0.refresh_membership() is True
            assert coord_1.refresh_membership() is True

            st0 = sync_0.sync_once()
            st1 = sync_1.sync_once()

            managed_0 = {s["camera_id"] for s in mgr_0.list_sessions() if s["managed"]}
            managed_1 = {s["camera_id"] for s in mgr_1.list_sessions() if s["managed"]}
            all_codes = {c["code"] for c in cameras}

            assert len(managed_0) > 0 and len(managed_1) > 0
            assert managed_0.isdisjoint(managed_1), "2 workers MUST NEVER process duplicate cameras"
            assert (managed_0 | managed_1) == all_codes
            assert st0["sharding"]["active_workers"] == ["worker-0", "worker-1"]
            assert st1["sharding"]["owned_cameras_count"] == len(managed_1)

            # Worker-1 shuts down gracefully -> ZREM + DEL + lease release -> Worker-0 takes over all 10 cameras
            sync_1.stop_background()
            mgr_1.stop_all()
            assert "worker-1" not in redis_srv.zsets.get("ppe:ai:workers:active", {})

            sync_0.sync_once()
            managed_0_after = {s["camera_id"] for s in mgr_0.list_sessions() if s["managed"]}
            assert managed_0_after == all_codes
            assert mgr_0.get_session("TEST-UI-CAM") is not None

            # Rejoin worker-1 -> worker-0 yields reassigned managed cameras, preserves TEST-UI-CAM
            assert coord_1.refresh_membership() is True
            sync_0.sync_once()
            sync_1.sync_once()
            managed_0_rebal = {s["camera_id"] for s in mgr_0.list_sessions() if s["managed"]}
            managed_1_rebal = {s["camera_id"] for s in mgr_1.list_sessions() if s["managed"]}
            assert managed_0_rebal.isdisjoint(managed_1_rebal)
            assert (managed_0_rebal | managed_1_rebal) == all_codes
            assert mgr_0.get_session("TEST-UI-CAM") is not None
    finally:
        try:
            mgr_0.stop_all()
        except Exception:
            pass
        try:
            mgr_1.stop_all()
        except Exception:
            pass
        redis_srv.close()


def test_redis_sharding_fails_closed_on_startup_outage_and_lease_loss():
    """In redis mode, unreachable Redis MUST fail closed (never fall back to total=1), preserving managed=False."""
    # 1. Startup outage before initial membership is known -> immediate fail-closed
    dead_coord = WorkerClusterCoordinator(
        mode="redis",
        worker_id="worker-dead",
        heartbeat_ttl_s=5.0,
        redis_endpoint=("127.0.0.1", 1, ""),
    )
    mgr = LiveEngineManager(max_sessions=8)
    sync_mgr = CameraSyncManager(manager=mgr, enable_reporting_sync=False, cluster_coordinator=dead_coord)
    try:
        with patch("app.live_engine.VideoReader"), patch("app.live_engine.Detector"):
            mgr.start_session(camera_id="MANUAL-SANDBOX", source="0", managed=False)
            mgr.start_session(camera_id="MANAGED-CAM", source="0", managed=True)

            with patch("app.live_sync.fetch_dynamic_live_max_sessions_sync", return_value=None), \
                 patch("app.live_sync.fetch_internal_active_streams_sync") as mock_fetch:
                status = sync_mgr.sync_once()

            mock_fetch.assert_not_called()
            assert status["last_sync_ok"] is False
            assert status["sharding"]["fail_closed"] is True
            assert dead_coord.owns_camera("CAM-01") is False
            assert mgr.get_session("MANAGED-CAM") is None, "managed=True must be stopped on fail-closed"
            assert mgr.get_session("MANUAL-SANDBOX") is not None, "managed=False Test-UI session must be preserved"
            mgr.stop_all()
    finally:
        mgr.stop_all()

    # 2. Mid-run Redis outage beyond lease_ms after initial membership -> fails closed & yields managed=True
    redis_srv = _MiniRedisServer()
    try:
        coord = WorkerClusterCoordinator(
            mode="redis",
            worker_id="worker-lease-loss",
            heartbeat_ttl_s=1.0,
            redis_endpoint=redis_srv.endpoint,
        )
        mgr2 = LiveEngineManager(max_sessions=8)
        sync2 = CameraSyncManager(manager=mgr2, enable_reporting_sync=False, cluster_coordinator=coord)
        cam = [
            {
                "id": "0199a001-0000-7000-8000-000000000099",
                "siteId": "0199a001-0000-7000-8000-0000000000aa",
                "code": "CAM-LEASE",
                "streamUrl": "rtsp://admin:pass@10.0.0.99:554/live",
                "status": "ONLINE",
                "config": {"enabled": True, "captureFps": 10},
            }
        ]
        with patch("app.live_sync.fetch_dynamic_live_max_sessions_sync", return_value=None), \
             patch("app.live_sync.fetch_internal_active_streams_sync", return_value=cam), \
             patch("app.live_sync.fetch_effective_rules_sync", return_value=None), \
             patch("app.live_engine.VideoReader"), \
             patch("app.live_engine.Detector"):
            mgr2.start_session(camera_id="MANUAL-KEEP", source="0", managed=False)
            st_ok = sync2.sync_once()
            assert st_ok["last_sync_ok"] is True
            assert mgr2.get_session("CAM-LEASE") is not None

            # Drop Redis and advance past lease_ms (1.0s)
            redis_srv.close()
            coord._last_healthy_mono = time.monotonic() - 2.0
            st_lost = sync2.sync_once()
            assert st_lost["last_sync_ok"] is False
            assert st_lost["sharding"]["fail_closed"] is True
            assert mgr2.get_session("CAM-LEASE") is None
            assert mgr2.get_session("MANUAL-KEEP") is not None
            mgr2.stop_all()
    finally:
        mgr2.stop_all()
        redis_srv.close()


def test_hot_reload_subscriber_per_worker_kafka_group_id_and_server_observability():
    sub_sharded = HotReloadSubscriber(
        redis_enabled=False,
        kafka_enabled=False,
        worker_id="ai-worker-2",
        sharding_active=True,
    )
    assert sub_sharded.resolve_kafka_group_id() == f"{config.AI_HOT_RELOAD_KAFKA_GROUP_ID}-ai-worker-2"
    assert sub_sharded.get_status()["kafka_group_id"].endswith("-ai-worker-2")

    sub_single = HotReloadSubscriber(
        redis_enabled=False,
        kafka_enabled=False,
        worker_id="0",
        sharding_active=False,
    )
    assert sub_single.resolve_kafka_group_id() == config.AI_HOT_RELOAD_KAFKA_GROUP_ID

    with TestClient(prod_server.app, base_url="http://localhost") as client, \
         patch.object(config, "INTERNAL_SERVICE_TOKEN", "m2m_test_token_32chars_minimum_ok"), \
         patch.object(config, "GATEWAY_INTERNAL_SECRET", ""):
        res_health = client.get("/health")
        assert res_health.status_code == 200
        assert "sharding" in res_health.json()
        assert "sharding_mode" in res_health.json()["sharding"]

        res_cfg = client.get(
            "/api/live/config",
            headers={"x-internal-service-token": "m2m_test_token_32chars_minimum_ok"},
        )
        assert res_cfg.status_code == 200
        assert "sharding" in res_cfg.json()


def test_static_sharding_rejects_ambiguous_non_numeric_worker_id_and_supports_explicit_list():
    with pytest.raises(ValueError, match="Invalid static AI_WORKER_ID"):
        WorkerClusterCoordinator(mode="static", worker_id="worker-alpha", worker_total=2)

    c_alpha = WorkerClusterCoordinator(
        mode="static",
        worker_id="worker-alpha",
        static_workers=["worker-beta", "worker-alpha"],
    )
    c_beta = WorkerClusterCoordinator(
        mode="static",
        worker_id="worker-beta",
        static_workers=["worker-alpha", "worker-beta"],
    )
    assert c_alpha.get_active_workers() == ["worker-alpha", "worker-beta"]
    assert c_beta.get_active_workers() == ["worker-alpha", "worker-beta"]

    cams = [f"CAM-{i}" for i in range(12)]
    owned_a = {c for c in cams if c_alpha.owns_camera(c)}
    owned_b = {c for c in cams if c_beta.owns_camera(c)}
    assert owned_a.isdisjoint(owned_b)
    assert (owned_a | owned_b) == set(cams)


def test_redis_background_heartbeat_keeps_worker_alive_and_honors_transient_grace():
    redis_srv = _MiniRedisServer()
    try:
        coord = WorkerClusterCoordinator(
            mode="redis",
            worker_id="worker-hb",
            heartbeat_ttl_s=5.0,
            heartbeat_interval_s=0.2,
            redis_endpoint=redis_srv.endpoint,
        )
        assert coord.refresh_membership() is True
        assert coord.owns_camera("CAM-HB-1", acquire_lease=True) is True
        initial_score = redis_srv.zsets["ppe:ai:workers:active"]["worker-hb"]

        coord.start_heartbeat()
        try:
            deadline = time.time() + 1.5
            while time.time() < deadline:
                if redis_srv.zsets.get("ppe:ai:workers:active", {}).get("worker-hb", 0.0) > initial_score:
                    break
                time.sleep(0.05)
            renewed_score = redis_srv.zsets.get("ppe:ai:workers:active", {}).get("worker-hb", 0.0)
            assert renewed_score > initial_score
        finally:
            coord.stop_heartbeat()

        # Simulate transient Redis error INSIDE lease_ms grace window -> already-held camera stays owned
        with patch.object(coord._redis, "acquire_or_renew_lease", side_effect=ConnectionError("transient blip")):
            coord._last_healthy_mono = time.monotonic() - 0.1
            assert coord.owns_camera("CAM-HB-1", acquire_lease=True) is True
            assert coord.fail_closed is False

            # Once elapsed >= lease_ms -> fails closed
            coord._last_healthy_mono = time.monotonic() - 6.0
            assert coord.owns_camera("CAM-HB-1", acquire_lease=True) is False
            assert coord.fail_closed is True
    finally:
        coord.stop_heartbeat()
        redis_srv.close()


def test_sync_once_stops_unowned_session_before_releasing_lease():
    events: list[str] = []

    class _FakeCoord:
        worker_id = "worker-0"
        is_sharding_active = True

        def refresh_membership(self) -> bool:
            return True

        def owns_camera(self, camera_key: str, *, acquire_lease: bool = True) -> bool:
            return False  # CAM-OLD became unowned

        def release_camera_lease(self, camera_key: str) -> None:
            events.append(f"release_lease:{camera_key}")

        def release_unowned_leases(self, owned_keys: set[str]) -> None:
            events.append("release_unowned_leases")

        def get_status(self, owned_cameras_count=None) -> dict:
            return {"sharding_mode": "redis", "owned_cameras_count": owned_cameras_count or 0}

    mgr = LiveEngineManager(max_sessions=4)
    orig_stop = mgr.stop_session

    def _spy_stop(cid: str) -> bool:
        events.append(f"stop_session:{cid}")
        return orig_stop(cid)

    mgr.stop_session = _spy_stop  # type: ignore[method-assign]

    sync_mgr = CameraSyncManager(
        manager=mgr,
        enable_reporting_sync=False,
        cluster_coordinator=_FakeCoord(),  # type: ignore[arg-type]
    )

    with patch("app.live_engine.VideoReader"), patch("app.live_engine.Detector"):
        mgr.start_session(camera_id="CAM-OLD", source="0", managed=True)
        with patch("app.live_sync.fetch_dynamic_live_max_sessions_sync", return_value=None), \
             patch("app.live_sync.fetch_internal_active_streams_sync", return_value=[
                 {
                     "id": "0199a001-0000-7000-8000-000000000077",
                     "siteId": "0199a001-0000-7000-8000-0000000000aa",
                     "code": "CAM-OLD",
                     "streamUrl": "rtsp://admin:pass@10.0.0.77:554/live",
                     "status": "ONLINE",
                     "config": {"enabled": True},
                 }
             ]):
            sync_mgr.sync_once()

    assert "stop_session:CAM-OLD" in events
    stop_idx = events.index("stop_session:CAM-OLD")
    rel_idx = events.index("release_camera_lease:CAM-OLD") if "release_camera_lease:CAM-OLD" in events else events.index("release_unowned_leases")
    assert stop_idx < rel_idx


def test_auxiliary_models_sandboxed_against_models_dir_at_http_and_session_boundaries(tmp_path: Path, monkeypatch):
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    valid_aux = models_dir / "pose_ok.pt"
    valid_aux.write_bytes(b"pt-pose")
    outside_pt = tmp_path / "outside.pt"
    outside_pt.write_bytes(b"pt-outside")

    monkeypatch.setattr(config, "MODELS_DIR", str(models_dir))
    monkeypatch.setattr(prod_server, "MODELS_DIR", models_dir)

    # 1. LiveStreamSession rejects traversal, URLs, and outside paths
    for bad_path in ("../../etc/passwd.pt", "https://evil.com/x.pt", str(outside_pt)):
        with pytest.raises(ValueError):
            LiveStreamSession(
                camera_id="CAM-AUX-SEC",
                source="0",
                auxiliary_models=[{"model_path": bad_path, "task": "pose"}],
            )

    # Valid file inside MODELS_DIR succeeds
    sess_ok = LiveStreamSession(
        camera_id="CAM-AUX-OK",
        source="0",
        auxiliary_models=[{"model_path": "models/pose_ok.pt", "task": "pose"}],
    )
    assert len(sess_ok.auxiliary_models) == 1
    assert Path(sess_ok.auxiliary_models[0].model_path).resolve() == valid_aux.resolve()
    sess_ok._shutdown_evidence_executor()

    # 2. HTTP endpoints (POST /api/live/start & PATCH /api/live/{id}/config) return 400 on bad auxiliary_models
    with TestClient(prod_server.app, base_url="http://localhost") as client, \
         patch.object(config, "INTERNAL_SERVICE_TOKEN", "m2m_test_token_32chars_minimum_ok"), \
         patch.object(config, "GATEWAY_INTERNAL_SECRET", ""):
        hdrs = {"x-internal-service-token": "m2m_test_token_32chars_minimum_ok"}
        res_start = client.post(
            "/api/live/start",
            headers=hdrs,
            json={
                "camera_id": "CAM-HTTP-SEC",
                "source": "0",
                "auxiliary_models": [{"model_path": "../outside.pt", "task": "pose"}],
            },
        )
        assert res_start.status_code == 400

        with patch("app.live_engine.VideoReader"), patch("app.live_engine.Detector"):
            res_ok = client.post(
                "/api/live/start",
                headers=hdrs,
                json={"camera_id": "CAM-HTTP-OK", "source": "0"},
            )
            assert res_ok.status_code == 200
            res_patch = client.patch(
                "/api/live/CAM-HTTP-OK/config",
                headers=hdrs,
                json={"auxiliary_models": [{"model_path": "https://evil.com/pose.pt", "task": "pose"}]},
            )
            assert res_patch.status_code == 400
            le.live_engine_manager.stop_all()

