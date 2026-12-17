"""Adapter for Member 2's object detection module.

Every detector is wrapped so ``detect(frame)`` returns:

    [{"label": "person", "confidence": 0.91, "bbox": [x1, y1, x2, y2] or None, "track_id": 1 or None}]

The team spec format ``{"object": "person", "confidence": 0.91, "track_id": 1}`` is
accepted as-is. ``bbox`` is optional: with it, announcements include the position
("on your left"); without it, the object is announced as ahead. ``track_id``
(ByteTrack) is used so the same tracked object is not announced again.

Loading order for ``--detector auto``:
1. Member 2's module, imported from ``SMARTSPECTACLES_DETECTOR``, ``--detector
   package.module:attr`` (attr = class to instantiate, or a function ``f(frame)``),
   or the spec location ``detection/object_detection.py``.
2. Ultralytics YOLOv8n + ByteTrack (``pip install ultralytics``), FP16 on GPU.
3. None: the app keeps running on the distance sensors and OCR, and says
   that object detection is unavailable.
"""

from __future__ import annotations

import importlib
import os
import random
import sys
from typing import Any, Callable, Iterable, Optional

import numpy as np

from config import YOLO_IMGSZ

Detection = dict[str, Any]

# Where Member 2's code is expected once merged; first match wins.
DEFAULT_MEMBER2_CANDIDATES = (
    "detection.object_detection:ObjectDetector",  # team spec folder structure
    "detection.object_detection:detect_objects",
    "detection.object_detection:detect",
    "detection.object_detector:ObjectDetector",
    "detection.detector:ObjectDetector",
    "computer_vision.detector:ObjectDetector",  # Member 2's standalone demo (process_frame)
)

# Same option under the names different detector classes use
_OPTION_ALIASES = {"conf_threshold": "confidence", "imgsz": "image_size"}

_LABEL_KEYS = ("label", "object", "name", "class_name", "class")
_CONF_KEYS = ("confidence", "conf", "score")
_BOX_KEYS = ("bbox", "bbox_xyxy", "box", "xyxy")
_TRACK_KEYS = ("track_id", "id", "track")


def _first(raw: dict, keys: tuple[str, ...], default: Any = None) -> Any:
    for key in keys:
        if raw.get(key) is not None:
            return raw[key]
    return default


def normalize_detection(raw: Any) -> Optional[Detection]:
    """Accept the common shapes detectors return and convert to the internal dict."""
    track_id = None
    if isinstance(raw, dict):
        label = _first(raw, _LABEL_KEYS)
        conf = _first(raw, _CONF_KEYS, 1.0)
        bbox = _first(raw, _BOX_KEYS)
        if bbox is None and {"x", "y", "w", "h"} <= raw.keys():
            bbox = [raw["x"], raw["y"], raw["x"] + raw["w"], raw["y"] + raw["h"]]
        track_id = _first(raw, _TRACK_KEYS)
    elif isinstance(raw, (list, tuple)) and len(raw) >= 2:
        label, conf = raw[0], raw[1]  # (label, confidence[, bbox[, track_id]])
        bbox = raw[2] if len(raw) > 2 else None
        track_id = raw[3] if len(raw) > 3 else None
    else:
        return None
    if label is None:
        return None
    box = None
    if bbox is not None:
        try:
            values = [float(v) for v in list(np.asarray(bbox).reshape(-1))[:4]]
        except (TypeError, ValueError):
            values = []
        box = values if len(values) == 4 else None
    try:
        confidence = float(conf)
    except (TypeError, ValueError):
        return None
    if track_id is not None:
        try:
            track_id = int(track_id)
        except (TypeError, ValueError):
            track_id = None
    out = {"label": str(label), "confidence": confidence, "bbox": box, "track_id": track_id}
    if isinstance(raw, dict):
        # Extra hints from Member 2's detect_detailed(): "left"/"ahead"/"right", near/mid/far, approaching
        for key in ("direction", "proximity", "approaching"):
            if raw.get(key) is not None:
                out[key] = raw[key]
    return out


def normalize_detections(raw: Iterable[Any]) -> list[Detection]:
    return [d for d in (normalize_detection(r) for r in (raw or [])) if d is not None]


class DetectorAdapter:
    """Wraps any callable returning detections and normalizes its output."""

    def __init__(self, name: str, fn: Callable[[np.ndarray], Any], detailed: bool = False,
                 list_key: str = "detections") -> None:
        self.name = name
        self._fn = fn
        self._detailed = detailed
        self._list_key = list_key
        self.last_info: dict[str, Any] = {}

    def detect(self, frame: np.ndarray) -> list[Detection]:
        result = self._fn(frame)
        if self._detailed:
            # detection/ detect_detailed(): {"detections": [...], "latency_ms", "fps", "low_light", ...}
            # computer_vision/ process_frame(): ({"objects": [...], "inference_ms", ...}, annotated_frame)
            if isinstance(result, tuple):
                result = result[0]
            self.last_info = {k: v for k, v in result.items() if k not in ("objects", "detections", "new_announcements")}
            result = result.get(self._list_key, [])
        return normalize_detections(result)


class _OnceFilter:
    """Lets each log message through once (ultralytics repeats some warnings on every frame)."""

    def __init__(self) -> None:
        self._seen: set[str] = set()

    def filter(self, record: Any) -> bool:
        msg = record.getMessage()
        if msg in self._seen:
            return False
        self._seen.add(msg)
        return True


def _quiet_repeated_ultralytics_warnings() -> None:
    import logging

    logger = logging.getLogger("ultralytics")
    if not any(isinstance(f, _OnceFilter) for f in logger.filters):
        logger.addFilter(_OnceFilter())


def _import_spec(spec: str, options: Optional[dict[str, Any]] = None) -> DetectorAdapter:
    module_name, _, attr = spec.partition(":")
    module = importlib.import_module(module_name)
    target = getattr(module, attr or "ObjectDetector")
    if "ultralytics" in sys.modules:
        _quiet_repeated_ultralytics_warnings()
    if isinstance(target, type):
        obj = None
        for opts in (options or {}, {_OPTION_ALIASES.get(k, k): v for k, v in (options or {}).items()}):
            try:
                obj = target(**opts)  # conf_threshold/imgsz (detection/) or confidence/image_size (computer_vision/)
                break
            except TypeError:
                continue
        if obj is None:
            obj = target()
        if hasattr(obj, "load_model"):
            obj.load_model()  # load weights now, not on the first frame
        if hasattr(obj, "detect_detailed"):
            # Prefer the detailed output: it carries bbox/direction (the spec's detect() has none)
            return DetectorAdapter(f"{spec}.detect_detailed", obj.detect_detailed, detailed=True)
        if hasattr(obj, "process_frame"):
            return DetectorAdapter(f"{spec}.process_frame", obj.process_frame, detailed=True, list_key="objects")
        for method in ("detect", "predict", "__call__"):
            if hasattr(obj, method):
                return DetectorAdapter(spec, getattr(obj, method))
        raise TypeError(f"{spec} has no detect/predict method")
    return DetectorAdapter(spec, target)


def _yolo_adapter(weights: str = "yolov8n.pt") -> DetectorAdapter:
    """YOLOv8n with ByteTrack IDs; FP16 + small input size on CUDA for low latency."""
    import torch
    from ultralytics import YOLO  # optional dependency

    model = YOLO(weights)
    cuda = torch.cuda.is_available()

    def run(frame: np.ndarray) -> list[Detection]:
        result = model.track(
            frame,
            persist=True,  # keep ByteTrack state between frames
            tracker="bytetrack.yaml",
            imgsz=YOLO_IMGSZ,
            half=cuda,
            device=0 if cuda else "cpu",
            verbose=False,
        )[0]
        names = result.names
        ids = result.boxes.id.int().tolist() if result.boxes.id is not None else [None] * len(result.boxes)
        return [
            {
                "label": names[int(box.cls[0])],
                "confidence": float(box.conf[0]),
                "bbox": box.xyxy[0].tolist(),
                "track_id": tid,
            }
            for box, tid in zip(result.boxes, ids)
        ]

    return DetectorAdapter(f"ultralytics:{weights}+bytetrack ({'cuda fp16' if cuda else 'cpu'})", run)


class SimulatedDetector:
    """Scripted detections for demos and tests without Member 2's model."""

    name = "simulated"
    _SCENES = [
        [],
        [("person", 0.92, (260, 100, 380, 470))],
        [("chair", 0.81, (30, 250, 160, 460)), ("chair", 0.77, (120, 260, 200, 450))],
        [("door", 0.70, (470, 40, 620, 470))],
        [("car", 0.88, (200, 120, 460, 420))],
        [("person", 0.90, (100, 60, 560, 479))],
    ]

    def __init__(self, seed: int = 7) -> None:
        self._rng = random.Random(seed)
        self._scene = 0

    def detect(self, frame: np.ndarray) -> list[Detection]:
        if self._rng.random() < 0.15:
            self._scene = self._rng.randrange(len(self._SCENES))
        return [
            {"label": l, "confidence": c, "bbox": list(b), "track_id": 100 * self._scene + i}
            for i, (l, c, b) in enumerate(self._SCENES[self._scene])
        ]


def load_detector(spec: str = "auto", options: Optional[dict[str, Any]] = None) -> tuple[Optional[Any], str]:
    """Return (detector or None, human-readable description).

    ``options`` are passed to a detector class constructor (Member 2: conf_threshold, imgsz).
    """
    spec = (spec or "auto").strip()
    if spec in ("none", "off"):
        return None, "disabled"
    if spec in ("sim", "simulate", "simulated"):
        return SimulatedDetector(), "simulated"
    if spec == "yolo":
        det = _yolo_adapter()
        return det, det.name
    if spec != "auto":
        det = _import_spec(spec, options)
        return det, det.name

    errors = []
    candidates = [os.environ["SMARTSPECTACLES_DETECTOR"]] if os.environ.get("SMARTSPECTACLES_DETECTOR") else []
    for candidate in candidates + list(DEFAULT_MEMBER2_CANDIDATES):
        try:
            det = _import_spec(candidate, options)
            return det, det.name
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{candidate}: {exc}")
    try:
        det = _yolo_adapter()
        return det, det.name
    except Exception as exc:  # noqa: BLE001
        errors.append(f"ultralytics: {exc}")
    return None, "unavailable (" + "; ".join(errors[-2:]) + ")"
