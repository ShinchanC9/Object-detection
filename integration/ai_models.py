"""Optional AI add-ons for the detection loop: hazard model + monocular depth.

* Hazard detector (``hazard_detection.detector.HazardDetector``): stairs, potholes, kerbs, ...
  that the COCO model cannot see. Its detections carry ``hazard: True``.
* Depth estimator (``depth.estimator.DepthEstimator``): metric depth from the camera image,
  so every object gets an approximate ``distance_m``. When the front ToF sensor measures
  something within range, the depth scale is calibrated against it.

Both are optional: a missing package, missing weights or a load error only disables that
feature (reported in ``status``). Models load in a background thread so the app starts
immediately; until a model is ready, frames pass through unchanged.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Callable, Optional

import numpy as np

from config import DISTANCE_MAX_VALID_CM

Detection = dict[str, Any]


def _load_hazard(spec: str) -> Any:
    from hazard_detection.detector import HazardDetector

    det = HazardDetector() if spec == "auto" else HazardDetector(model_path=spec)
    if hasattr(det, "load"):
        det.load()
    elif hasattr(det, "load_model"):
        det.load_model()
    return det


def _load_depth(spec: str) -> Any:
    from depth.estimator import DepthEstimator

    est = DepthEstimator() if spec == "auto" else DepthEstimator(model_id=spec)
    est.load()
    if hasattr(est, "warm_up"):
        est.warm_up()
    return est


class AIPipeline:
    """Adds hazard detections and per-object distances to the primary detector's output."""

    def __init__(
        self,
        hazards: str = "auto",
        depth: str = "auto",
        hazard_loader: Callable[[str], Any] = _load_hazard,
        depth_loader: Callable[[str], Any] = _load_depth,
        on_log: Optional[Callable[[dict[str, Any]], None]] = None,
    ) -> None:
        self.hazard_spec = (hazards or "none").strip()
        self.depth_spec = (depth or "none").strip()
        self._loaders = {"hazards": hazard_loader, "depth": depth_loader}
        self._on_log = on_log
        self.hazard_detector: Any = None
        self.depth_estimator: Any = None
        self.status: dict[str, str] = {
            "hazards": "disabled" if self.hazard_spec in ("none", "off") else "loading",
            "depth": "disabled" if self.depth_spec in ("none", "off") else "loading",
        }
        self.last_depth_map: Optional[np.ndarray] = None
        self.timings_ms: dict[str, list[float]] = {"hazards": [], "depth": []}
        self.calibrations = 0
        self._thread: Optional[threading.Thread] = None

    # ------------------------------------------------------------------ loading
    def start(self, background: bool = True) -> "AIPipeline":
        if background:
            self._thread = threading.Thread(target=self._load_all, name="ai-load", daemon=True)
            self._thread.start()
        else:
            self._load_all()
        return self

    def wait_ready(self, timeout: Optional[float] = None) -> None:
        if self._thread is not None:
            self._thread.join(timeout)

    def _load_all(self) -> None:
        for name, spec in (("hazards", self.hazard_spec), ("depth", self.depth_spec)):
            if self.status[name] == "disabled":
                continue
            t0 = time.monotonic()
            try:
                model = self._loaders[name](spec)
            except Exception as exc:  # noqa: BLE001 - optional feature: report, keep running
                self.status[name] = f"unavailable: {type(exc).__name__}: {exc}"
            else:
                if name == "hazards":
                    self.hazard_detector = model
                else:
                    self.depth_estimator = model
                self.status[name] = "ready"
            self._log({"event": "ai_model", "model": name, "status": self.status[name],
                       "load_sec": round(time.monotonic() - t0, 2)})

    # ------------------------------------------------------------------ per frame
    def augment(self, frame: np.ndarray, detections: list[Detection],
                front_cm: Optional[float] = None) -> list[Detection]:
        """Return primary detections + hazard detections, each with ``distance_m`` when known."""
        out = list(detections)
        hazard = self.hazard_detector
        if hazard is not None:
            t0 = time.monotonic()
            try:
                found = hazard.detect(frame)
            except Exception as exc:  # noqa: BLE001
                self._disable("hazards", exc)
            else:
                for det in found or []:
                    if det.get("label") is None:
                        continue
                    out.append({"track_id": None, **det, "hazard": True})
                self._timing("hazards", t0)

        depth = self.depth_estimator
        # Depth only when there is something to measure (objects) or to calibrate (ToF reading)
        if depth is not None and (out or front_cm is not None):
            t0 = time.monotonic()
            try:
                depth_map = depth.estimate(frame)
                self.last_depth_map = depth_map
                if front_cm is not None and 0 < front_cm <= DISTANCE_MAX_VALID_CM and hasattr(depth, "calibrate"):
                    depth.calibrate(front_cm, depth_map)
                    self.calibrations += 1
                for det in out:
                    if det.get("bbox") is not None and det.get("distance_m") is None:
                        dist = depth.object_distance(depth_map, det["bbox"])
                        if dist is not None and np.isfinite(dist) and dist > 0:
                            det["distance_m"] = round(float(dist), 2)
            except Exception as exc:  # noqa: BLE001
                self._disable("depth", exc)
            else:
                self._timing("depth", t0)
        return out

    # ------------------------------------------------------------------ helpers
    def _disable(self, name: str, exc: Exception) -> None:
        if name == "hazards":
            self.hazard_detector = None
        else:
            self.depth_estimator = None
        self.status[name] = f"failed: {type(exc).__name__}: {exc}"
        self._log({"event": "ai_model", "model": name, "status": self.status[name]})

    def _timing(self, name: str, t0: float) -> None:
        values = self.timings_ms[name]
        values.append((time.monotonic() - t0) * 1000.0)
        del values[:-500]

    def _log(self, record: dict[str, Any]) -> None:
        print(f"[AI] {record['model']}: {record['status']}")
        if self._on_log is not None:
            self._on_log(record)

    def summary(self) -> dict[str, Any]:
        def med(v: list[float]) -> Optional[float]:
            return round(sorted(v)[len(v) // 2], 1) if v else None

        return {
            "status": dict(self.status),
            "hazards_ms_median": med(self.timings_ms["hazards"]),
            "depth_ms_median": med(self.timings_ms["depth"]),
            "depth_calibrations": self.calibrations,
            "depth_scale": getattr(self.depth_estimator, "scale", None),
        }
