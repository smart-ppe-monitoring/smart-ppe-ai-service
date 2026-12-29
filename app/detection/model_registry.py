"""Shared YOLO Model Weights Registry & Thread-Safe Bounded Inference Queue.

Mục tiêu Phase 4:
- Nhiều camera dùng chung 1 instance trọng số mô hình (VRAM/RAM) theo khóa `(model_path, device, task)`.
- Bảo vệ suy luận bằng `infer_lock` + hàng đợi FIFO giới hạn dung lượng (`AI_INFER_QUEUE_MAX_SIZE`)
  và timeout (`AI_INFER_WAIT_TIMEOUT_S`), giải phóng lock ngay sau `predict()` để hậu xử lý/ByteTrack/Rules
  của các camera chạy song song.
- Tuyệt đối KHÔNG mutate `model.conf`/`model.imgsz` trên model dùng chung và KHÔNG gọi `model.track(persist=True)`.
- Hỗ trợ LRU eviction an toàn theo `ref_count == 0` (`AI_MODEL_CACHE_MAX_MODELS`).
"""

from __future__ import annotations

from collections import OrderedDict, deque
import logging
from pathlib import Path
import threading
import time
from typing import Any, Callable, Iterable, Optional

import torch
from ultralytics import YOLO

from app import config

logger = logging.getLogger("model_registry")

SharedModelKey = tuple[str, str, str]  # (normalized_model_path, device, task)


class DetectorError(Exception):
    """Lỗi tải model hoặc chạy inference."""


class InferenceQueueFullError(DetectorError):
    """Hàng đợi inference của model đang quá tải (đạt AI_INFER_QUEUE_MAX_SIZE)."""


class InferenceTimeoutError(DetectorError, TimeoutError):
    """Hết thời gian chờ tới lượt inference (vượt AI_INFER_WAIT_TIMEOUT_S)."""


def auto_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def normalize_model_path(model_path: Optional[str]) -> str:
    raw = str(model_path or getattr(config, "MODEL_PATH", "") or getattr(config, "YOLO_MODEL_PATH", "")).strip()
    if not raw:
        return ""
    p = Path(raw)
    if not p.is_absolute() and not p.exists():
        root_candidate = Path(__file__).resolve().parent.parent.parent / p
        if root_candidate.exists():
            p = root_candidate
    try:
        return str(p.resolve())
    except OSError:
        return str(p)


def resolve_device(device: Optional[str] = None) -> str:
    dev = (device if device is not None else getattr(config, "DEVICE", "")) or ""
    dev_clean = str(dev).strip()
    return dev_clean if dev_clean else auto_device()


class SharedModelEntry:
    """Một trọng số model dùng chung giữa nhiều camera với khóa suy luận và hàng đợi FIFO có giới hạn."""

    def __init__(
        self,
        key: SharedModelKey,
        model: Any,
        *,
        queue_max_size: Optional[int] = None,
        wait_timeout_s: Optional[float] = None,
    ) -> None:
        self.key: SharedModelKey = key
        self.model_path: str = key[0]
        self.device: str = key[1]
        self.task: str = key[2]
        self._model: Any = model

        self.infer_lock = threading.Lock()
        self._queue_cond = threading.Condition()
        self._waiters: deque[int] = deque()
        self._next_ticket: int = 0
        self._in_flight: bool = False

        self.queue_max_size: int = max(
            1,
            int(
                queue_max_size
                if queue_max_size is not None
                else getattr(config, "AI_INFER_QUEUE_MAX_SIZE", 64)
            ),
        )
        self.wait_timeout_s: float = max(
            0.05,
            float(
                wait_timeout_s
                if wait_timeout_s is not None
                else getattr(config, "AI_INFER_WAIT_TIMEOUT_S", 5.0)
            ),
        )
        self.ref_count: int = 0
        self.created_at: float = time.monotonic()
        self.last_used_at: float = self.created_at
        self.total_inferences: int = 0
        self.max_observed_queue_depth: int = 0

    @property
    def current_queue_depth(self) -> int:
        with self._queue_cond:
            return len(self._waiters) + (1 if self._in_flight else 0)

    def predict(
        self,
        frame: Any,
        *,
        imgsz: int,
        conf: float,
        device: Optional[str] = None,
        classes: Optional[list[int]] = None,
        timeout_s: Optional[float] = None,
        **extra_kwargs: Any,
    ) -> Any:
        """Chạy stateless `model.predict()` qua hàng đợi FIFO giới hạn và `infer_lock`."""
        wait_limit = max(0.01, float(timeout_s if timeout_s is not None else self.wait_timeout_s))
        effective_device = resolve_device(device) if device is not None else self.device

        with self._queue_cond:
            if self._in_flight or self._waiters:
                if len(self._waiters) >= self.queue_max_size:
                    raise InferenceQueueFullError(
                        f"Hàng đợi suy luận model '{Path(self.model_path).name}' đã đầy ({self.queue_max_size})"
                    )
                ticket = self._next_ticket
                self._next_ticket += 1
                self._waiters.append(ticket)
                if len(self._waiters) > self.max_observed_queue_depth:
                    self.max_observed_queue_depth = len(self._waiters)
                deadline = time.monotonic() + wait_limit
                try:
                    while self._in_flight or (self._waiters and self._waiters[0] != ticket):
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise InferenceTimeoutError(
                                f"Hết thời gian chờ suy luận ({wait_limit:.2f}s) cho model '{Path(self.model_path).name}'"
                            )
                        self._queue_cond.wait(timeout=remaining)
                except BaseException:
                    was_head = bool(self._waiters and self._waiters[0] == ticket)
                    try:
                        self._waiters.remove(ticket)
                    except ValueError:
                        pass
                    if was_head and not self._in_flight:
                        self._queue_cond.notify_all()
                    raise
                if self._waiters and self._waiters[0] == ticket:
                    self._waiters.popleft()
            self._in_flight = True

        try:
            with self.infer_lock:
                kwargs: dict[str, Any] = {
                    "imgsz": int(imgsz),
                    "conf": float(conf),
                    "device": effective_device,
                    "verbose": False,
                }
                if classes is not None:
                    kwargs["classes"] = classes
                kwargs.update(extra_kwargs)
                result = self._model.predict(frame, **kwargs)
                self.last_used_at = time.monotonic()
                self.total_inferences += 1
                return result
        except DetectorError:
            raise
        except Exception as exc:
            raise DetectorError(f"Lỗi chạy inference trên model '{self.model_path}': {exc}") from exc
        finally:
            with self._queue_cond:
                self._in_flight = False
                self._queue_cond.notify_all()


class SharedModelRegistry:
    """Registry singleton quản lý trọng số model dùng chung theo LRU an toàn ref-count."""

    def __init__(self, max_models: Optional[int] = None) -> None:
        self._lock = threading.Lock()
        self._entries: OrderedDict[SharedModelKey, SharedModelEntry] = OrderedDict()
        self._loading: dict[SharedModelKey, threading.Event] = {}
        self._max_models_override: Optional[int] = max(1, int(max_models)) if max_models is not None else None

    @property
    def max_models(self) -> int:
        if self._max_models_override is not None:
            return self._max_models_override
        return max(1, int(getattr(config, "AI_MODEL_CACHE_MAX_MODELS", 8)))

    def set_max_models(self, max_models: int) -> int:
        val = max(1, int(max_models))
        with self._lock:
            self._max_models_override = val
            self._evict_lru_idle_unlocked(target_max=val)
        return val

    @staticmethod
    def make_key(
        model_path: Optional[str],
        device: Optional[str] = None,
        task: str = "detect",
    ) -> SharedModelKey:
        norm_path = normalize_model_path(model_path)
        dev = resolve_device(device)
        norm_task = str(task or "detect").strip().lower() or "detect"
        return (norm_path, dev, norm_task)

    def _evict_lru_idle_unlocked(self, target_max: Optional[int] = None) -> int:
        cap = target_max if target_max is not None else self.max_models
        evicted = 0
        while len(self._entries) >= cap:
            victim_key: Optional[SharedModelKey] = None
            for candidate_key, candidate_entry in self._entries.items():
                if candidate_entry.ref_count <= 0 and candidate_entry.current_queue_depth == 0:
                    victim_key = candidate_key
                    break
            if victim_key is None:
                break
            self._entries.pop(victim_key, None)
            evicted += 1
        return evicted

    def acquire(
        self,
        model_path: Optional[str],
        device: Optional[str] = None,
        task: str = "detect",
        *,
        loader: Optional[Callable[[str, str, str], Any]] = None,
        queue_max_size: Optional[int] = None,
        wait_timeout_s: Optional[float] = None,
    ) -> SharedModelEntry:
        """Lấy hoặc nạp mới SharedModelEntry theo key `(norm_path, device, task)` và tăng `ref_count`."""
        key = self.make_key(model_path, device=device, task=task)
        norm_path, eff_device, eff_task = key

        while True:
            wait_event: Optional[threading.Event] = None
            should_load = False
            with self._lock:
                existing = self._entries.get(key)
                if existing is not None:
                    existing.ref_count += 1
                    existing.last_used_at = time.monotonic()
                    self._entries.move_to_end(key)
                    return existing
                inflight = self._loading.get(key)
                if inflight is not None:
                    wait_event = inflight
                else:
                    # Evict idle LRU models TRƯỚC khi nạp model mới để tránh đỉnh VRAM 2x
                    self._evict_lru_idle_unlocked(target_max=self.max_models)
                    wait_event = threading.Event()
                    self._loading[key] = wait_event
                    should_load = True

            if not should_load:
                assert wait_event is not None
                wait_event.wait(timeout=30.0)
                continue

            # Nạp model bên ngoài self._lock để không chặn các model/camera khác
            try:
                if loader is not None:
                    raw_model = loader(norm_path, eff_device, eff_task)
                else:
                    raw_model = YOLO(norm_path)
            except Exception as exc:
                with self._lock:
                    ev = self._loading.pop(key, None)
                    if ev is not None:
                        ev.set()
                raise DetectorError(f"Không tải được model '{model_path or norm_path}': {exc}") from exc

            entry = SharedModelEntry(
                key=key,
                model=raw_model,
                queue_max_size=queue_max_size,
                wait_timeout_s=wait_timeout_s,
            )
            with self._lock:
                self._evict_lru_idle_unlocked(target_max=self.max_models)
                entry.ref_count = 1
                self._entries[key] = entry
                self._entries.move_to_end(key)
                ev = self._loading.pop(key, None)
                if ev is not None:
                    ev.set()
            return entry

    def release(self, entry: Optional[SharedModelEntry]) -> None:
        if entry is None:
            return
        with self._lock:
            cached = self._entries.get(entry.key)
            if cached is entry:
                entry.ref_count = max(0, entry.ref_count - 1)
                entry.last_used_at = time.monotonic()

    def evict_idle(
        self,
        *,
        keep_keys: Optional[Iterable[SharedModelKey]] = None,
        keep_model_path: Optional[str] = None,
    ) -> int:
        keep_key_set = set(keep_keys or ())
        keep_norm = normalize_model_path(keep_model_path) if keep_model_path else ""
        removed = 0
        with self._lock:
            for k in list(self._entries.keys()):
                entry = self._entries[k]
                if k in keep_key_set:
                    continue
                if keep_norm and k[0] == keep_norm:
                    continue
                if entry.ref_count <= 0 and entry.current_queue_depth == 0:
                    self._entries.pop(k, None)
                    removed += 1
        return removed

    def get_entry(
        self,
        model_path: Optional[str],
        device: Optional[str] = None,
        task: str = "detect",
    ) -> Optional[SharedModelEntry]:
        key = self.make_key(model_path, device=device, task=task)
        with self._lock:
            return self._entries.get(key)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            for ev in self._loading.values():
                ev.set()
            self._loading.clear()

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "max_models": self.max_models,
                "cached_models": len(self._entries),
                "entries": [
                    {
                        "model_path": Path(k[0]).name if k[0] else "",
                        "device": k[1],
                        "task": k[2],
                        "ref_count": e.ref_count,
                        "total_inferences": e.total_inferences,
                        "queue_depth": e.current_queue_depth,
                        "max_observed_queue_depth": e.max_observed_queue_depth,
                    }
                    for k, e in self._entries.items()
                ],
            }


shared_model_registry = SharedModelRegistry()
