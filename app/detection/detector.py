"""VI-02: Detector — tải model YOLO (dùng chung trọng số qua SharedModelRegistry), chạy stateless inference.

Phase 4:
- Trọng số model được chia sẻ giữa nhiều camera qua `shared_model_registry` (khóa theo `(model_path, device, task)`).
- Bảo vệ suy luận qua `SharedModelEntry.predict()` (`infer_lock` + bounded FIFO queue).
- Tracking ByteTrack được tách hoàn toàn khỏi `YOLO` sang `PerCameraByteTracker` (KHÔNG dùng `model.track(persist=True)`).
"""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Any, Optional

import torch
from ultralytics import YOLO

from app import config
from app.detection.adapter import Detection, normalize_results
from app.detection.model_registry import (
    DetectorError,
    SharedModelEntry,
    normalize_model_path,
    shared_model_registry,
)
from app.detection.tracker import PerCameraByteTracker

_ORIGINAL_YOLO = YOLO


def auto_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def compute_inference_conf(
    default_conf: float,
    person_conf: float,
    class_conf_map: dict[str, float] | None = None,
) -> float:
    """Tính ngưỡng inference nền thấp nhất để không làm rơi sớm các lớp cần ngưỡng thấp hơn."""
    candidates = [float(default_conf), float(person_conf)]
    if class_conf_map:
        candidates.extend(float(v) for v in class_conf_map.values())
    return max(0.10, min(candidates))


def _is_mock_yolo() -> bool:
    return (
        YOLO is not _ORIGINAL_YOLO
        or not isinstance(YOLO, type)
        or getattr(YOLO, "__module__", "").startswith("unittest.mock")
    )


class Detector:
    def __init__(
        self,
        model_path: Optional[str] = None,
        imgsz: Optional[int] = None,
        conf: Optional[float] = None,
        device: Optional[str] = None,
        track: bool = True,
        *,
        task: str = "detect",
        shared_weights: bool = True,
        tracker: Optional[PerCameraByteTracker] = None,
        camera_id: str = "CAM-DEFAULT",
    ) -> None:
        raw_path = model_path or config.MODEL_PATH
        self.model_path = raw_path
        if self.model_path:
            p = Path(self.model_path)
            if not p.is_absolute() and not p.exists():
                root_candidate = Path(__file__).resolve().parent.parent.parent / p
                if root_candidate.exists():
                    self.model_path = str(root_candidate)
        self.imgsz = imgsz or config.MODEL_IMGSZ
        self.conf = conf if conf is not None else config.CONFIDENCE_THRESHOLD
        self.device = device or config.DEVICE or auto_device()
        self.track = bool(track)
        self.task = str(task or "detect").strip().lower() or "detect"
        self.shared_weights = bool(shared_weights)
        self.camera_id = str(camera_id or "CAM-DEFAULT")

        self._model: Any = None
        self._registry_entry: Optional[SharedModelEntry] = None
        self._tracker: Optional[PerCameraByteTracker] = tracker
        self._lock = threading.Lock()

    def load(self) -> "Detector":
        with self._lock:
            if self._registry_entry is not None or self._model is not None:
                return self
            if self.shared_weights and not _is_mock_yolo():
                entry = shared_model_registry.acquire(
                    self.model_path,
                    device=self.device,
                    task=self.task,
                )
                self._registry_entry = entry
                self._model = entry._model
            else:
                try:
                    self._model = YOLO(self.model_path)
                except Exception as e:
                    raise DetectorError(f"Không tải được model '{self.model_path}': {e}") from e
            if self.track and self._tracker is None:
                self._tracker = PerCameraByteTracker(camera_id=self.camera_id)
        return self

    def close(self) -> None:
        """Giải phóng tham chiếu tới SharedModelEntry (idempotent)."""
        with self._lock:
            entry = self._registry_entry
            self._registry_entry = None
            self._model = None
        if entry is not None:
            shared_model_registry.release(entry)

    def predict_raw(
        self,
        frame: Any,
        *,
        conf: Optional[float] = None,
        imgsz: Optional[int] = None,
        classes: Optional[list[int]] = None,
    ) -> tuple[Any, int, int]:
        """Chạy `predict()` phi trạng thái (stateless) trả về `(ultralytics_result, frame_w, frame_h)`."""
        if self._model is None and self._registry_entry is None:
            self.load()
        eff_conf = float(conf if conf is not None else self.conf)
        eff_imgsz = int(imgsz if imgsz is not None else self.imgsz)
        h, w = frame.shape[:2]

        entry = self._registry_entry
        if entry is not None:
            results = entry.predict(
                frame,
                imgsz=eff_imgsz,
                conf=eff_conf,
                device=self.device,
                classes=classes,
            )
        else:
            kwargs: dict[str, Any] = {
                "imgsz": eff_imgsz,
                "conf": eff_conf,
                "device": self.device,
                "verbose": False,
            }
            if classes is not None:
                kwargs["classes"] = classes
            results = self._model.predict(frame, **kwargs)

        first = results[0] if isinstance(results, (list, tuple)) and len(results) > 0 else results
        return first, int(w), int(h)

    def detect(
        self,
        frame: Any,
        *,
        tracker: Optional[PerCameraByteTracker] = None,
        conf: Optional[float] = None,
        imgsz: Optional[int] = None,
        extra_aliases: Optional[dict[str, str]] = None,
    ) -> list[Detection]:
        """Chạy stateless inference trên 1 frame rồi gắn `track_id` qua `PerCameraByteTracker`."""
        result0, w, h = self.predict_raw(frame, conf=conf, imgsz=imgsz)
        detections = normalize_results(result0, w, h, extra_aliases=extra_aliases)
        active_tracker = tracker if tracker is not None else (self._tracker if self.track else None)
        if active_tracker is not None:
            return active_tracker.update(detections, frame=frame)
        return detections

    def reset_tracker(self) -> None:
        """Reset trạng thái PerCameraByteTracker của riêng phiên này (không đụng BaseTrack toàn cục)."""
        if self._tracker is not None:
            self._tracker.reset()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
