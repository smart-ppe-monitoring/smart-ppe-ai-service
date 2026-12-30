"""VI-03 (Phase 4): Per-Camera Independent ByteTrack Wrapper.

Khắc phục triệt để lỗi rò rỉ trạng thái toàn cục trong Ultralytics `BYTETracker`:
1. Trong `ultralytics==8.4.11`, `STrack.activate()` gọi `BaseTrack.next_id()` (biến lớp
   `BaseTrack._count` dùng chung toàn tiến trình) và `BYTETracker.reset()` gọi
   `STrack.reset_id()` làm reset `BaseTrack._count = 0` cho MỌI camera đang chạy!
2. `PerCameraByteTracker` tạo một lớp `_CameraSTrack(STrack)` riêng cho từng phiên bản
   tracker với bộ đếm `_id_counter` và lock nội bộ; `reset_id()` là no-op đối với
   `BaseTrack._count` toàn cục.
3. Bảo vệ `update()` / `reset()` bằng lock riêng của từng camera để an toàn đa luồng.
4. Hỗ trợ cả Ultralytics `Results`/`Boxes` lẫn `list[Detection]` thuần (không cần file `.pt`).
"""

from __future__ import annotations

from dataclasses import dataclass
import threading
from types import SimpleNamespace
from typing import Any, Iterable, Optional, Sequence

import numpy as np
from ultralytics.trackers.byte_tracker import BYTETracker, STrack

from app.detection.adapter import Detection, normalize_results


class _DetBoxesAdapter:
    """Adapter tương thích interface `.xyxy`, `.xywh`, `.conf`, `.cls`, indexing của Ultralytics Boxes."""

    def __init__(
        self,
        xyxy: np.ndarray,
        conf: np.ndarray,
        cls: np.ndarray,
    ) -> None:
        self.xyxy = np.asarray(xyxy, dtype=np.float32).reshape(-1, 4)
        self.conf = np.asarray(conf, dtype=np.float32).reshape(-1)
        self.cls = np.asarray(cls, dtype=np.float32).reshape(-1)
        if len(self.xyxy) > 0:
            w = np.maximum(0.0, self.xyxy[:, 2] - self.xyxy[:, 0])
            h = np.maximum(0.0, self.xyxy[:, 3] - self.xyxy[:, 1])
            cx = self.xyxy[:, 0] + 0.5 * w
            cy = self.xyxy[:, 1] + 0.5 * h
            self.xywh = np.stack([cx, cy, w, h], axis=1).astype(np.float32)
        else:
            self.xywh = np.zeros((0, 4), dtype=np.float32)

    def __len__(self) -> int:
        return int(self.xyxy.shape[0])

    def __getitem__(self, item: Any) -> "_DetBoxesAdapter":
        return _DetBoxesAdapter(
            self.xyxy[item],
            self.conf[item],
            self.cls[item],
        )


def _bbox_iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix1 = max(float(a[0]), float(b[0]))
    iy1 = max(float(a[1]), float(b[1]))
    ix2 = min(float(a[2]), float(b[2]))
    iy2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    area_b = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    denom = area_a + area_b - inter
    return (inter / denom) if denom > 0.0 else 0.0


@dataclass(frozen=True)
class ByteTrackerConfig:
    track_high_thresh: float = 0.25
    track_low_thresh: float = 0.1
    new_track_thresh: float = 0.25
    track_buffer: int = 30
    match_thresh: float = 0.8
    fuse_score: bool = True


class PerCameraByteTracker:
    """Bộ theo dõi ByteTrack độc lập hoàn toàn cho từng camera (zero state bleed)."""

    def __init__(
        self,
        camera_id: str,
        *,
        frame_rate: int = 30,
        track_high_thresh: float = 0.25,
        track_low_thresh: float = 0.1,
        new_track_thresh: float = 0.25,
        track_buffer: int = 30,
        match_thresh: float = 0.8,
        fuse_score: bool = True,
        track_id_offset: int = 0,
        tracked_classes: Optional[Iterable[str]] = None,
    ) -> None:
        self.camera_id = str(camera_id or "CAM-01")
        self.track_id_offset = max(0, int(track_id_offset))
        self.tracked_classes: Optional[set[str]] = (
            {str(c).strip().lower() for c in tracked_classes if str(c).strip()}
            if tracked_classes is not None
            else None
        )
        self._lock = threading.Lock()
        self._id_lock = threading.Lock()
        self._id_counter = 0

        self._args = SimpleNamespace(
            tracker_type="bytetrack",
            track_high_thresh=float(track_high_thresh),
            track_low_thresh=float(track_low_thresh),
            new_track_thresh=float(new_track_thresh),
            track_buffer=max(1, int(track_buffer)),
            match_thresh=float(match_thresh),
            fuse_score=bool(fuse_score),
        )
        self._frame_rate = max(1, int(frame_rate))

        owner = self

        class _CameraSTrack(STrack):
            @staticmethod
            def next_id() -> int:
                return owner._alloc_track_id()

            @staticmethod
            def reset_id() -> None:
                return None

        self._strack_cls = _CameraSTrack

        class _OwnerIdIterator:
            def __iter__(self) -> "_OwnerIdIterator":
                return self

            def __next__(self) -> int:
                return owner._alloc_track_id()

        class _IsolatedBYTETracker(BYTETracker):
            def __init__(self, args: Any, frame_rate: int = 30) -> None:
                self._ids: Any = _OwnerIdIterator()
                base_init: Any = super().__init__
                try:
                    base_init(args, frame_rate=frame_rate)
                except TypeError:
                    base_init(args)
                    self.max_time_lost = int(frame_rate / 30.0 * args.track_buffer)
                self._ids = _OwnerIdIterator()

            def init_track(self, results, img: np.ndarray | None = None) -> list[STrack]:
                if len(results) == 0:
                    return []
                bboxes = results.xywhr if hasattr(results, "xywhr") else results.xywh
                bboxes = np.concatenate([bboxes, np.arange(len(bboxes)).reshape(-1, 1)], axis=-1)
                return [owner._strack_cls(xywh, s, c) for (xywh, s, c) in zip(bboxes, results.conf, results.cls)]

            def reset_id(self) -> None:  # type: ignore[override]
                self._ids = _OwnerIdIterator()

            def reset(self) -> None:
                self.tracked_stracks = []
                self.lost_stracks = []
                self.removed_stracks = []
                self.frame_id = 0
                self.kalman_filter = self.get_kalmanfilter()
                owner._reset_id_counter()
                self._ids = _OwnerIdIterator()

        self._tracker = _IsolatedBYTETracker(args=self._args, frame_rate=self._frame_rate)
        self._class_to_id: dict[str, int] = {}

    def _alloc_track_id(self) -> int:
        with self._id_lock:
            self._id_counter += 1
            return self.track_id_offset + self._id_counter

    def _reset_id_counter(self) -> None:
        with self._id_lock:
            self._id_counter = 0

    @staticmethod
    def reset_id() -> None:
        """No-op bảo vệ BaseTrack._count toàn cục khỏi bị reset nhầm."""
        return None

    def reset(self) -> None:
        """Reset trạng thái theo dõi và bộ đếm ID riêng của camera này."""
        with self._lock:
            self._tracker.reset()

    def _get_cls_id(self, class_name: str) -> int:
        key = str(class_name or "").strip().lower()
        cid = self._class_to_id.get(key)
        if cid is None:
            cid = len(self._class_to_id)
            self._class_to_id[key] = cid
        return cid

    def update_boxes(self, det_boxes: Any, img: Optional[np.ndarray] = None) -> np.ndarray:
        """Chạy `BYTETracker.update()` trực tiếp trên Ultralytics `Boxes` hoặc `_DetBoxesAdapter`."""
        with self._lock:
            if det_boxes is None or len(det_boxes) == 0:
                empty = _DetBoxesAdapter(
                    np.zeros((0, 4), dtype=np.float32),
                    np.zeros((0,), dtype=np.float32),
                    np.zeros((0,), dtype=np.float32),
                )
                return self._tracker.update(empty, img=img)
            return self._tracker.update(det_boxes, img=img)

    def update(
        self,
        detections: Sequence[Detection],
        frame: Optional[np.ndarray] = None,
    ) -> list[Detection]:
        """Gán `track_id` độc lập theo camera lên `list[Detection]` (không dùng `model.track(persist=True)`)."""
        out: list[Detection] = [
            Detection(
                class_name=d.class_name,
                confidence=float(d.confidence),
                bbox=tuple(d.bbox),
                track_id=None,
                extra=dict(getattr(d, "extra", None) or {}),
            )
            for d in detections
        ]

        track_indices: list[int] = []
        for idx, d in enumerate(out):
            if self.tracked_classes is None or d.class_name in self.tracked_classes:
                track_indices.append(idx)

        with self._lock:
            if not track_indices:
                empty = _DetBoxesAdapter(
                    np.zeros((0, 4), dtype=np.float32),
                    np.zeros((0,), dtype=np.float32),
                    np.zeros((0,), dtype=np.float32),
                )
                self._tracker.update(empty, img=frame)
                return out

            xyxy = np.asarray([out[i].bbox for i in track_indices], dtype=np.float32)
            confs = np.asarray([float(out[i].confidence) for i in track_indices], dtype=np.float32)
            cls_ids = np.asarray(
                [float(self._get_cls_id(out[i].class_name)) for i in track_indices],
                dtype=np.float32,
            )
            adapter = _DetBoxesAdapter(xyxy=xyxy, conf=confs, cls=cls_ids)
            tracks = self._tracker.update(adapter, img=frame)

        if tracks is None or len(tracks) == 0:
            return out

        # Ánh xạ track_id về lại từng Detection cùng lớp có IoU cao nhất (1-1 greedy)
        candidate_pairs: list[tuple[float, int, int]] = []
        for t_row in tracks:
            tx1, ty1, tx2, ty2, tid, _score, t_cls = (
                float(t_row[0]),
                float(t_row[1]),
                float(t_row[2]),
                float(t_row[3]),
                int(t_row[4]),
                float(t_row[5]),
                int(round(float(t_row[6]))),
            )
            t_box = (tx1, ty1, tx2, ty2)
            for det_idx in track_indices:
                det_cls = self._get_cls_id(out[det_idx].class_name)
                if det_cls != t_cls:
                    continue
                iou = _bbox_iou(t_box, out[det_idx].bbox)
                if iou >= 0.25:
                    candidate_pairs.append((iou, det_idx, tid))

        candidate_pairs.sort(key=lambda item: item[0], reverse=True)
        used_dets: set[int] = set()
        used_tids: set[int] = set()
        for _iou, det_idx, tid in candidate_pairs:
            if det_idx in used_dets or tid in used_tids:
                continue
            out[det_idx].track_id = tid
            used_dets.add(det_idx)
            used_tids.add(tid)

        return out

    def update_results(
        self,
        results: Any,
        frame: np.ndarray,
        *,
        frame_w: Optional[int] = None,
        frame_h: Optional[int] = None,
        extra_aliases: Optional[dict[str, str]] = None,
    ) -> list[Detection]:
        """Chuẩn hóa Ultralytics `Results` và gán `track_id` qua ByteTrack riêng của camera."""
        if frame_h is None or frame_w is None:
            h, w = frame.shape[:2]
        else:
            w, h = int(frame_w), int(frame_h)
        detections = normalize_results(results, w, h, extra_aliases=extra_aliases)
        return self.update(detections, frame=frame)
