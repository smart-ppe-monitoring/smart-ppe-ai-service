"""Phase 4 Automated Tests: Shared Model Weights Registry, Bounded Inference Queue & Per-Camera ByteTrack."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from ultralytics.trackers.basetrack import BaseTrack

from app import config
from app import live_engine as le
from app.detection.adapter import Detection
from app.detection.detector import Detector
from app.detection.model_registry import (
    InferenceQueueFullError,
    InferenceTimeoutError,
    SharedModelRegistry,
    shared_model_registry,
)
from app.detection.tracker import PerCameraByteTracker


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


class _FakeModel:
    """Fake YOLO weight instance that fails if .track() is called or .conf is mutated or concurrent predict() occurs."""

    def __init__(self, path: str, *, delay_s: float = 0.0) -> None:
        self.path = path
        self.delay_s = delay_s
        self._initial_conf = object()
        self.conf = self._initial_conf
        self.imgsz = 640
        self._active_calls = 0
        self._max_concurrent = 0
        self._state_lock = threading.Lock()
        self.observed_confs: list[float] = []
        self.predict_calls = 0

    def track(self, *_args, **_kwargs):
        raise AssertionError("Shared weights MUST NEVER call model.track(..., persist=True)")

    def predict(self, frame, *, imgsz: int, conf: float, device: str, verbose: bool = False, **_kw):
        with self._state_lock:
            self._active_calls += 1
            if self._active_calls > self._max_concurrent:
                self._max_concurrent = self._active_calls
            assert self.conf is self._initial_conf, "Shared model.conf must NEVER be mutated"
            self.observed_confs.append(float(conf))
            self.predict_calls += 1
        try:
            if self.delay_s > 0:
                time.sleep(self.delay_s)
            boxes = _FakeBoxes([(40.0, 40.0, 140.0, 240.0, 0.92, 0)])
            res = SimpleNamespace(names={0: "person"}, boxes=boxes)
            return [res]
        finally:
            with self._state_lock:
                self._active_calls -= 1


@pytest.fixture(autouse=True)
def _clean_registry():
    shared_model_registry.clear()
    yield
    shared_model_registry.clear()


def test_shared_model_registry_reuses_weights_and_enforces_key_isolation(tmp_path: Path):
    model_a = tmp_path / "yolo_shared.pt"
    model_a.write_bytes(b"weights-a")

    load_count = {"n": 0}

    def _loader(norm_path: str, device: str, task: str):
        load_count["n"] += 1
        return _FakeModel(f"{norm_path}:{device}:{task}")

    reg = SharedModelRegistry(max_models=4)
    e1 = reg.acquire(str(model_a), device="cpu", task="detect", loader=_loader)
    e2 = reg.acquire(str(model_a), device="cpu", task="detect", loader=_loader)
    assert e1 is e2
    assert e1._model is e2._model
    assert e1.ref_count == 2
    assert load_count["n"] == 1

    # Different task produces separate entry
    e_pose = reg.acquire(str(model_a), device="cpu", task="pose", loader=_loader)
    assert e_pose is not e1
    assert e_pose.ref_count == 1
    assert load_count["n"] == 2

    reg.release(e1)
    assert e1.ref_count == 1
    reg.release(e2)
    assert e1.ref_count == 0
    reg.release(e_pose)
    assert e_pose.ref_count == 0


def test_shared_model_registry_concurrent_cold_load_deduplicates_weights(tmp_path: Path):
    model_p = tmp_path / "cold.pt"
    model_p.write_bytes(b"weights-cold")
    loads = {"count": 0}
    load_lock = threading.Lock()

    def _slow_loader(norm_path: str, _dev: str, _task: str):
        time.sleep(0.05)
        with load_lock:
            loads["count"] += 1
        return _FakeModel(norm_path)

    reg = SharedModelRegistry(max_models=4)
    with ThreadPoolExecutor(max_workers=6) as pool:
        entries = list(pool.map(lambda _: reg.acquire(str(model_p), device="cpu", task="detect", loader=_slow_loader), range(6)))

    assert loads["count"] == 1
    assert len({id(e) for e in entries}) == 1
    assert entries[0].ref_count == 6
    for e in entries:
        reg.release(e)


def test_shared_model_entry_serializes_inference_and_never_mutates_conf(tmp_path: Path):
    model_p = tmp_path / "concurrent.pt"
    model_p.write_bytes(b"w")
    fake_model = _FakeModel(str(model_p), delay_s=0.015)

    reg = SharedModelRegistry(max_models=4)
    entry = reg.acquire(str(model_p), device="cpu", task="detect", loader=lambda *_: fake_model)
    frame = np.zeros((320, 320, 3), dtype=np.uint8)

    def _run_cam(cam_idx: int):
        conf_val = 0.4 + cam_idx * 0.05
        out = entry.predict(frame, imgsz=640, conf=conf_val, device="cpu")
        assert len(out) == 1
        return conf_val

    with ThreadPoolExecutor(max_workers=6) as pool:
        confs = list(pool.map(_run_cam, range(6)))

    assert fake_model._max_concurrent == 1, "infer_lock must serialize model.predict()"
    assert fake_model.predict_calls == 6
    assert sorted(fake_model.observed_confs) == sorted(confs)
    assert fake_model.conf is fake_model._initial_conf
    reg.release(entry)


def test_shared_model_entry_bounded_queue_and_timeout(tmp_path: Path):
    model_p = tmp_path / "bounded.pt"
    model_p.write_bytes(b"w")
    entered = threading.Event()
    release_first = threading.Event()

    class _BlockingModel:
        def predict(self, *_args, **_kwargs):
            entered.set()
            release_first.wait(timeout=2.0)
            return [SimpleNamespace(names={0: "person"}, boxes=_FakeBoxes([]))]

    reg = SharedModelRegistry(max_models=4)
    entry = reg.acquire(
        str(model_p),
        device="cpu",
        task="detect",
        loader=lambda *_: _BlockingModel(),
        queue_max_size=1,
        wait_timeout_s=0.15,
    )
    frame = np.zeros((64, 64, 3), dtype=np.uint8)

    t1 = threading.Thread(target=lambda: entry.predict(frame, imgsz=640, conf=0.5))
    t1.start()
    assert entered.wait(timeout=1.0)

    # Waiter #1 occupies the single queue slot and times out
    t2_exc: list[BaseException] = []
    t2_waiting = threading.Event()

    def _waiter():
        t2_waiting.set()
        try:
            entry.predict(frame, imgsz=640, conf=0.5, timeout_s=0.25)
        except BaseException as exc:
            t2_exc.append(exc)

    t2 = threading.Thread(target=_waiter)
    t2.start()
    assert t2_waiting.wait(timeout=1.0)
    time.sleep(0.05)

    # Waiter #2 exceeds queue_max_size=1 -> immediate InferenceQueueFullError
    with pytest.raises(InferenceQueueFullError):
        entry.predict(frame, imgsz=640, conf=0.5, timeout_s=0.5)

    t2.join(timeout=1.5)
    release_first.set()
    t1.join(timeout=1.5)
    assert len(t2_exc) == 1 and isinstance(t2_exc[0], InferenceTimeoutError)
    reg.release(entry)


def test_shared_model_registry_lru_evicts_only_zero_ref_count(tmp_path: Path):
    m1 = tmp_path / "m1.pt"
    m2 = tmp_path / "m2.pt"
    m3 = tmp_path / "m3.pt"
    for m in (m1, m2, m3):
        m.write_bytes(b"w")

    reg = SharedModelRegistry(max_models=2)
    e1 = reg.acquire(str(m1), device="cpu", loader=lambda p, *_: _FakeModel(p))
    e2 = reg.acquire(str(m2), device="cpu", loader=lambda p, *_: _FakeModel(p))
    # Keep e1 active (ref_count=1), release e2 (ref_count=0)
    reg.release(e2)
    assert e1.ref_count == 1
    assert e2.ref_count == 0

    # Acquiring m3 evicts e2 (idle), NEVER e1 (active)
    e3 = reg.acquire(str(m3), device="cpu", loader=lambda p, *_: _FakeModel(p))
    assert reg.get_entry(str(m1), device="cpu") is e1
    assert reg.get_entry(str(m2), device="cpu") is None
    assert reg.get_entry(str(m3), device="cpu") is e3

    reg.release(e1)
    reg.release(e3)
    removed = reg.evict_idle(keep_model_path=str(m3))
    assert removed == 1
    assert reg.get_entry(str(m1), device="cpu") is None
    assert reg.get_entry(str(m3), device="cpu") is e3


def test_preload_and_evict_unified_with_shared_model_registry(tmp_path: Path, monkeypatch):
    m_v1 = tmp_path / "v1.pt"
    m_v2 = tmp_path / "v2.pt"
    m_v1.write_bytes(b"v1")
    m_v2.write_bytes(b"v2")

    fake_v1 = _FakeModel(str(m_v1))
    monkeypatch.setattr(config, "DEVICE", "cpu")
    with patch("app.detection.model_registry.YOLO", return_value=fake_v1):
        with le._DETECTOR_POOL_LOCK:
            le._DETECTOR_POOL.clear()
        le.preload_detector(str(m_v1))
        # Preload warms shared_model_registry directly without duplicating in _DETECTOR_POOL
        with le._DETECTOR_POOL_LOCK:
            assert len(le._DETECTOR_POOL) == 0

    entry = shared_model_registry.get_entry(str(m_v1), device="cpu", task="detect")
    assert entry is not None
    assert entry.ref_count == 0
    assert fake_v1.predict_calls == 1

    removed = le.evict_unused_detectors(keep_model_path=str(m_v2))
    assert removed >= 1
    assert shared_model_registry.get_entry(str(m_v1), device="cpu", task="detect") is None


def test_per_camera_bytetrack_zero_state_bleed_and_isolated_reset():
    """Camera A & Camera B track independently; resetting Camera A never resets Camera B or BaseTrack._count."""
    BaseTrack._count = 777  # Sentinel proving global BaseTrack._count is untouched

    tracker_a = PerCameraByteTracker("CAM-A", frame_rate=25)
    tracker_b = PerCameraByteTracker("CAM-B", frame_rate=25)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    # Frame 1 on both cameras: CAM-A has 1 person, CAM-B has 2 persons
    a_f1 = tracker_a.update(
        [Detection("person", 0.95, (50, 50, 130, 260))],
        frame=frame,
    )
    b_f1 = tracker_b.update(
        [
            Detection("person", 0.95, (100, 60, 180, 260)),
            Detection("person", 0.94, (350, 60, 430, 260)),
        ],
        frame=frame,
    )
    assert [d.track_id for d in a_f1] == [1]
    assert [d.track_id for d in b_f1] == [1, 2]
    assert BaseTrack._count == 777

    # Frame 2: slight movement preserves IDs
    a_f2 = tracker_a.update(
        [Detection("person", 0.95, (55, 52, 135, 262))],
        frame=frame,
    )
    b_f2 = tracker_b.update(
        [
            Detection("person", 0.95, (104, 60, 184, 260)),
            Detection("person", 0.94, (354, 60, 434, 260)),
        ],
        frame=frame,
    )
    assert [d.track_id for d in a_f2] == [1]
    assert [d.track_id for d in b_f2] == [1, 2]

    # Reset Camera A & invoke reset_id(): Camera B continues uninterrupted, BaseTrack._count untouched
    tracker_a.reset()
    PerCameraByteTracker.reset_id()
    assert BaseTrack._count == 777

    # Camera B frame 3 retains IDs [1, 2] and assigns ID 3 to a new person at frame 3 -> frame 4
    b_f3 = tracker_b.update(
        [
            Detection("person", 0.95, (108, 60, 188, 260)),
            Detection("person", 0.94, (358, 60, 438, 260)),
            Detection("person", 0.92, (500, 60, 580, 260)),
        ],
        frame=frame,
    )
    b_f4 = tracker_b.update(
        [
            Detection("person", 0.95, (110, 60, 190, 260)),
            Detection("person", 0.94, (360, 60, 440, 260)),
            Detection("person", 0.92, (502, 60, 582, 260)),
        ],
        frame=frame,
    )
    assert [d.track_id for d in b_f3[:2]] == [1, 2]
    assert [d.track_id for d in b_f4] == [1, 2, 3]

    # Camera A restarts cleanly from ID 1
    a_restarted = tracker_a.update(
        [Detection("person", 0.95, (60, 50, 140, 260))],
        frame=frame,
    )
    assert [d.track_id for d in a_restarted] == [1]
    assert BaseTrack._count == 777


def test_per_camera_bytetrack_concurrent_threads_isolation():
    """6 concurrent cameras running 20 frames each keep independent continuous tracks without bleed."""
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    def _run_camera(cam_idx: int) -> tuple[int, list[int]]:
        tr = PerCameraByteTracker(f"CAM-CONC-{cam_idx}", frame_rate=25)
        ids: list[int] = []
        for step in range(20):
            x = 40 + step * 3
            dets = [
                Detection("person", 0.92, (x, 50, x + 80, 260)),
                Detection("helmet", 0.90, (x + 20, 50, x + 60, 90)),
            ]
            out = tr.update(dets, frame=frame)
            p_tid = out[0].track_id
            assert p_tid == 1, f"CAM-{cam_idx} expected continuous person track_id=1 at step {step}, got {p_tid}"
            ids.append(p_tid)
        return cam_idx, ids

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(_run_camera, range(6)))

    assert len(results) == 6
    assert all(ids == [1] * 20 for _, ids in results)


def test_detector_uses_shared_weights_and_per_camera_tracker_without_persist(tmp_path: Path):
    model_p = tmp_path / "shared_ppe.pt"
    model_p.write_bytes(b"pt")
    fake_weights = _FakeModel(str(model_p))
    yolo_instantiations = {"count": 0}

    def _fake_yolo_ctor(_path: str):
        yolo_instantiations["count"] += 1
        return fake_weights

    class _FakeYOLOClass:
        def __new__(cls, path: str):
            return _fake_yolo_ctor(path)

    with patch("app.detection.detector._ORIGINAL_YOLO", _FakeYOLOClass), \
         patch("app.detection.detector.YOLO", _FakeYOLOClass), \
         patch("app.detection.model_registry.YOLO", _FakeYOLOClass):
        det_a = Detector(model_path=str(model_p), conf=0.75, device="cpu", imgsz=640, track=False, camera_id="CAM-A").load()
        det_b = Detector(model_path=str(model_p), conf=0.55, device="cpu", imgsz=640, track=False, camera_id="CAM-B").load()
        tr_a = PerCameraByteTracker("CAM-A")
        tr_b = PerCameraByteTracker("CAM-B")

        try:
            assert yolo_instantiations["count"] == 1
            assert det_a._model is det_b._model
            assert det_a._registry_entry is det_b._registry_entry
            assert det_a._registry_entry.ref_count == 2

            frame = np.zeros((320, 320, 3), dtype=np.uint8)
            out_a = det_a.detect(frame, tracker=tr_a, conf=0.75)
            out_b = det_b.detect(frame, tracker=tr_b, conf=0.55)
            assert out_a[0].track_id == 1
            assert out_b[0].track_id == 1
            assert fake_weights.observed_confs == [0.75, 0.55]
        finally:
            det_a.close()
            det_b.close()

        entry = shared_model_registry.get_entry(str(model_p), device="cpu", task="detect")
        assert entry is not None and entry.ref_count == 0


def test_two_concurrent_live_sessions_share_weights_and_isolate_bytetrack(tmp_path: Path):
    """End-to-end: 2 LiveStreamSession running concurrently share 1 model instance and keep independent ByteTrack IDs."""
    model_p = tmp_path / "live_shared.pt"
    model_p.write_bytes(b"pt-live")
    fake_weights = _FakeModel(str(model_p))
    yolo_inits = {"n": 0}

    class _FakeYOLOClass:
        def __new__(cls, _path: str):
            yolo_inits["n"] += 1
            return fake_weights

    frame = np.zeros((240, 320, 3), dtype=np.uint8)

    class _ThreeFrameReader:
        is_stream = True
        fps = 25.0
        original_source = "rtsp://93.184.216.34:554/live"

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

        def __iter__(self):
            for idx in (1, 2, 3):
                time.sleep(0.03)
                yield (idx, frame.copy())

        def release(self):
            pass

    with patch("app.detection.detector._ORIGINAL_YOLO", _FakeYOLOClass), \
         patch("app.detection.detector.YOLO", _FakeYOLOClass), \
         patch("app.detection.model_registry.YOLO", _FakeYOLOClass), \
         patch("app.live_engine.VideoReader", side_effect=lambda *_a, **_kw: _ThreeFrameReader()):
        s1 = le.LiveStreamSession(
            camera_id="CAM-LIVE-1",
            source="rtsp://93.184.216.34:554/live",
            model_path=str(model_p),
            confidence_threshold=0.72,
            dispatch_enabled=False,
            enable_scene_cut=False,
            target_fps=25.0,
            ai_fps=25.0,
        )
        s2 = le.LiveStreamSession(
            camera_id="CAM-LIVE-2",
            source="rtsp://93.184.216.34:554/live",
            model_path=str(model_p),
            confidence_threshold=0.62,
            dispatch_enabled=False,
            enable_scene_cut=False,
            target_fps=25.0,
            ai_fps=25.0,
        )
        s1.start()
        s2.start()
        s1._thread.join(timeout=4.0)
        s2._thread.join(timeout=4.0)
        s1.stop()
        s2.stop()

    assert yolo_inits["n"] == 1
    assert fake_weights.predict_calls >= 2
    assert fake_weights.conf is fake_weights._initial_conf
    entry = shared_model_registry.get_entry(str(model_p), device="cpu", task="detect")
    if entry is None:
        # Depending on config.DEVICE in test environment, look up any matching entry
        assert shared_model_registry.stats()["cached_models"] == 1
        assert shared_model_registry.stats()["entries"][0]["ref_count"] == 0
    else:
        assert entry.ref_count == 0


def test_auxiliary_pipeline_hot_reload_and_no_refcount_leak_on_aux_load_failure(tmp_path: Path, monkeypatch):
    """1. update_config(auxiliary_models=...) hot-reloads MultiModelPipeline & releases old refs.
    2. If MultiModelPipeline.load() fails after primary Detector.load(), primary ref_count does NOT leak.
    """
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    primary_pt = models_dir / "primary.pt"
    aux_a_pt = models_dir / "aux_a.pt"
    aux_b_pt = models_dir / "aux_b.pt"
    bad_aux_pt = models_dir / "bad_aux.pt"
    for p in (primary_pt, aux_a_pt, aux_b_pt, bad_aux_pt):
        p.write_bytes(b"weights")

    monkeypatch.setattr(config, "MODELS_DIR", str(models_dir))
    monkeypatch.setattr(config, "DEVICE", "cpu")

    fake_primary = _FakeModel(str(primary_pt))
    fake_aux_a = _FakeModel(str(aux_a_pt))
    fake_aux_b = _FakeModel(str(aux_b_pt))

    def _yolo_factory(path: str):
        name = Path(path).name
        if name == "primary.pt":
            return fake_primary
        if name == "aux_a.pt":
            return fake_aux_a
        if name == "aux_b.pt":
            return fake_aux_b
        raise RuntimeError("corrupt aux weights")

    class _FakeYOLOClass:
        def __new__(cls, path: str):
            return _yolo_factory(path)

    # Case 1: aux_load failure cleans up primary ref_count (no leak)
    frame = np.zeros((240, 320, 3), dtype=np.uint8)

    class _SimpleReader:
        is_stream = True
        fps = 25.0
        original_source = "rtsp://93.184.216.34:554/live"

        def __init__(self, count: int = 3) -> None:
            self._count = count

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

        def __iter__(self):
            for idx in range(1, self._count + 1):
                time.sleep(0.05)
                yield (idx, frame.copy())

        def release(self):
            pass

    with patch("app.detection.detector._ORIGINAL_YOLO", _FakeYOLOClass), \
         patch("app.detection.detector.YOLO", _FakeYOLOClass), \
         patch("app.detection.model_registry.YOLO", _FakeYOLOClass), \
         patch("app.live_engine.VideoReader", side_effect=lambda *_a, **_kw: _SimpleReader()):
        sess_fail = le.LiveStreamSession(
            camera_id="CAM-AUX-FAIL",
            source="rtsp://93.184.216.34:554/live",
            model_path=str(primary_pt),
            auxiliary_models=[{"model_path": "models/bad_aux.pt", "task": "detect"}],
            dispatch_enabled=False,
            auto_reconnect=False,
            enable_scene_cut=False,
        )
        sess_fail.start()
        sess_fail._thread.join(timeout=3.0)
        assert sess_fail.status == "error"
        sess_fail.stop()

    primary_entry = shared_model_registry.get_entry(str(primary_pt), device="cpu", task="detect")
    assert primary_entry is not None
    assert primary_entry.ref_count == 0, "Primary ref_count must not leak when aux load fails"

    # Case 2: hot-reload auxiliary_models consumes _pending_aux_reload & releases old aux entry
    with patch("app.detection.detector._ORIGINAL_YOLO", _FakeYOLOClass), \
         patch("app.detection.detector.YOLO", _FakeYOLOClass), \
         patch("app.detection.model_registry.YOLO", _FakeYOLOClass), \
         patch("app.live_engine.VideoReader", side_effect=lambda *_a, **_kw: _SimpleReader(count=15)):
        sess_hot = le.LiveStreamSession(
            camera_id="CAM-AUX-HOT",
            source="rtsp://93.184.216.34:554/live",
            model_path=str(primary_pt),
            auxiliary_models=[{"model_path": "models/aux_a.pt", "task": "detect", "conf": 0.4}],
            dispatch_enabled=False,
            auto_reconnect=False,
            enable_scene_cut=False,
            ai_fps=25.0,
        )
        sess_hot.start()
        deadline = time.time() + 2.0
        while time.time() < deadline and sess_hot._multi_model_pipeline is None:
            time.sleep(0.02)
        assert sess_hot._multi_model_pipeline is not None
        assert shared_model_registry.get_entry(str(aux_a_pt), device="cpu", task="detect").ref_count == 1

        # Hot-update auxiliary_models from aux_a -> aux_b
        sess_hot.update_config(auxiliary_models=[{"model_path": "models/aux_b.pt", "task": "detect", "conf": 0.4}])
        deadline = time.time() + 2.0
        while time.time() < deadline:
            ent_b = shared_model_registry.get_entry(str(aux_b_pt), device="cpu", task="detect")
            if ent_b is not None and ent_b.ref_count == 1:
                break
            time.sleep(0.02)

        assert shared_model_registry.get_entry(str(aux_a_pt), device="cpu", task="detect").ref_count == 0
        assert shared_model_registry.get_entry(str(aux_b_pt), device="cpu", task="detect").ref_count == 1
        sess_hot.stop()

    assert shared_model_registry.get_entry(str(aux_b_pt), device="cpu", task="detect").ref_count == 0
    assert shared_model_registry.get_entry(str(primary_pt), device="cpu", task="detect").ref_count == 0


