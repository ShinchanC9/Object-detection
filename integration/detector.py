"""Adapter for Member 2's object detection module.

Every detector is wrapped so ``detect(frame)`` returns the agreed format:

    [{"label": "person", "confidence": 0.91, "bbox": [x1, y1, x2, y2]}, ...]

Loading order for ``--detector auto``:
1. Member 2's module, imported from ``SMARTSPECTACLES_DETECTOR`` or ``--detector
   package.module:attr`` (attr = class to instantiate, or a function ``f(frame)``).
2. Ultralytics YOLO (``pip install ultralytics``), with ``yolov8n.pt``.
3. None: the app keeps running on the distance sensor and OCR, and says
   that object detection is unavailable.
"""

from __future__ import annotations

import importlib
import os
import random
from typing import Any, Callable, Iterable, Optional

import numpy as np

Detection = dict[str, Any]

# Where Member 2's code is expected once merged; first match wins.
DEFAULT_MEMBER2_CANDIDATES = (
    "detection.object_detector:ObjectDetector",
    "detection.detector:ObjectDetector",
    "object_detection.detector:ObjectDetector",
)


def normalize_detection(raw: Any) -> Optional[Detection]:
    """Accept the common shapes detectors return and convert to the agreed dict."""
    if isinstance(raw, dict):
        label = raw.get("label", raw.get("name", raw.get("class_name", raw.get("class"))))
        conf = raw.get("confidence", raw.get("conf", raw.get("score", 1.0)))
        bbox = raw.get("bbox", raw.get("box", raw.get("xyxy")))
        if bbox is None and {"x", "y", "w", "h"} <= raw.keys():
            bbox = [raw["x"], raw["y"], raw["x"] + raw["w"], raw["y"] + raw["h"]]
    elif isinstance(raw, (list, tuple)) and len(raw) >= 3:
        label, conf, bbox = raw[0], raw[1], raw[2]  # (label, confidence, bbox)
    else:
        return None
    if label is None or bbox is None:
        return None
    try:
        box = [float(v) for v in list(np.asarray(bbox).reshape(-1))[:4]]
    except (TypeError, ValueError):
        return None
    if len(box) != 4:
        return None
    return {"label": str(label), "confidence": float(conf), "bbox": box}


def normalize_detections(raw: Iterable[Any]) -> list[Detection]:
    return [d for d in (normalize_detection(r) for r in (raw or [])) if d is not None]


class DetectorAdapter:
    """Wraps any callable returning detections and normalizes its output."""

    def __init__(self, name: str, fn: Callable[[np.ndarray], Iterable[Any]]) -> None:
        self.name = name
        self._fn = fn

    def detect(self, frame: np.ndarray) -> list[Detection]:
        return normalize_detections(self._fn(frame))


def _import_spec(spec: str) -> DetectorAdapter:
    module_name, _, attr = spec.partition(":")
    module = importlib.import_module(module_name)
    target = getattr(module, attr or "ObjectDetector")
    if isinstance(target, type):
        obj = target()
        for method in ("detect", "predict", "__call__"):
            if hasattr(obj, method):
                return DetectorAdapter(spec, getattr(obj, method))
        raise TypeError(f"{spec} has no detect/predict method")
    return DetectorAdapter(spec, target)


def _yolo_adapter(weights: str = "yolov8n.pt") -> DetectorAdapter:
    from ultralytics import YOLO  # optional dependency

    model = YOLO(weights)

    def run(frame: np.ndarray) -> list[Detection]:
        result = model(frame, verbose=False)[0]
        names = result.names
        out = []
        for box in result.boxes:
            out.append(
                {
                    "label": names[int(box.cls[0])],
                    "confidence": float(box.conf[0]),
                    "bbox": box.xyxy[0].tolist(),
                }
            )
        return out

    return DetectorAdapter(f"ultralytics:{weights}", run)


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
            {"label": l, "confidence": c, "bbox": list(b)} for l, c, b in self._SCENES[self._scene]
        ]


def load_detector(spec: str = "auto") -> tuple[Optional[Any], str]:
    """Return (detector or None, human-readable description)."""
    spec = (spec or "auto").strip()
    if spec in ("none", "off"):
        return None, "disabled"
    if spec in ("sim", "simulate", "simulated"):
        return SimulatedDetector(), "simulated"
    if spec == "yolo":
        det = _yolo_adapter()
        return det, det.name
    if spec != "auto":
        det = _import_spec(spec)
        return det, det.name

    errors = []
    candidates = [os.environ["SMARTSPECTACLES_DETECTOR"]] if os.environ.get("SMARTSPECTACLES_DETECTOR") else []
    for candidate in candidates + list(DEFAULT_MEMBER2_CANDIDATES):
        try:
            det = _import_spec(candidate)
            return det, det.name
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{candidate}: {exc}")
    try:
        det = _yolo_adapter()
        return det, det.name
    except Exception as exc:  # noqa: BLE001
        errors.append(f"ultralytics: {exc}")
    return None, "unavailable (" + "; ".join(errors[-2:]) + ")"
