"""Monocular metric depth for the AI Smart Spectacles (Depth Anything V2 Metric, Small).

Gives every YOLO box an approximate distance in metres from a single camera frame, so the
app can say "Person, 2 metres ahead" without a ToF sensor pointing at the object. When the
front ToF sensor does see something within 2 m, ``calibrate()`` corrects the model's global
scale from that reading.

Preprocessing is done with OpenCV + torch instead of the HF image processor (same ImageNet
mean/std and multiple-of-14 sizing as ``preprocessor_config.json``) because the PIL path costs
several milliseconds per frame on 320x240 input.
"""

from __future__ import annotations

from collections import deque
import os
from pathlib import Path
import threading
import time
from typing import Any, Optional, Sequence

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INDOOR_MODEL_ID = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"   # Hypersim, max 20 m
OUTDOOR_MODEL_ID = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf"  # VKITTI2, max 80 m
MODEL_ALIASES = {"indoor": INDOOR_MODEL_ID, "outdoor": OUTDOOR_MODEL_ID}

DEFAULT_MODEL_ID = INDOOR_MODEL_ID
DEFAULT_INPUT_SIZE = 518  # shorter side fed to the ViT (multiple of 14); see depth/README.md

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Fractions of the bbox (x0, x1, y0, y1) sampled by object_distance().
#   lower_center: the middle half horizontally and 30-90 % vertically. Box corners and the top
#   band are usually background (wall/sky behind a person's head); the very bottom row is often
#   floor in front of the object. What remains is mostly the object's own surface.
_BOX_REGIONS = {
    "lower_center": (0.25, 0.75, 0.30, 0.90),
    "center": (0.25, 0.75, 0.25, 0.75),
    "full": (0.0, 1.0, 0.0, 1.0),
}
# Percentile of the valid depths in the sampled region. Background leaks in as the *far* tail,
# so a low-ish percentile favours the object; 30 (not 0-10) stays robust to a few noisy pixels.
_OBJECT_PERCENTILE = 30.0

# Fractions of the frame (x0, x1, y0, y1) for nearest_obstacle(): the lower third = walking path.
_OBSTACLE_REGIONS = {
    "center": (1 / 3, 2 / 3, 2 / 3, 1.0),
    "left": (0.0, 1 / 3, 2 / 3, 1.0),
    "right": (2 / 3, 1.0, 2 / 3, 1.0),
    "full": (0.0, 1.0, 2 / 3, 1.0),
}
_OBSTACLE_PERCENTILE = 5.0

# Fractions of the frame sampled by calibrate(): the narrow cone of the front ToF sensor.
_CALIBRATION_REGIONS = {"center": (0.4, 0.6, 0.4, 0.6)}

_MIN_VALID_M = 0.05
_MIN_VALID_PIXELS = 4
_SCALE_MIN, _SCALE_MAX = 0.5, 2.0
_TOF_MAX_M = 2.0


def _crop(depth_map: np.ndarray, frac: tuple[float, float, float, float]) -> np.ndarray:
    h, w = depth_map.shape[:2]
    x0, x1, y0, y1 = frac
    return depth_map[int(y0 * h): max(int(y0 * h) + 1, int(round(y1 * h))),
                     int(x0 * w): max(int(x0 * w) + 1, int(round(x1 * w)))]


def _valid(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32).ravel()
    return values[np.isfinite(values) & (values > _MIN_VALID_M)]


class DepthEstimator:
    """Thread-safe wrapper around a Depth Anything V2 metric-depth model.

    ``model_id`` accepts a Hub id or the aliases ``"indoor"`` / ``"outdoor"``.
    ``input_size`` is the shorter side (pixels, rounded to a multiple of 14) fed to the network;
    the aspect ratio of the frame is kept. ``scale`` multiplies every depth returned.
    """

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        device: str = "auto",
        input_size: int = DEFAULT_INPUT_SIZE,
        fp16: bool = True,
        scale: float = 1.0,
        cache_dir: Optional[str] = None,
        calibration_alpha: float = 0.3,
        calibration_window: int = 5,
    ) -> None:
        self.model_id = MODEL_ALIASES.get(model_id, model_id)
        self.requested_device = device
        self.input_size = max(14, int(round(input_size / 14)) * 14)
        self.fp16_requested = fp16
        self.scale = float(scale)
        self.cache_dir = cache_dir or str(
            Path(os.environ.get("HF_HOME", PROJECT_ROOT / ".cache" / "huggingface")) / "hub"
        )
        self.calibration_alpha = float(calibration_alpha)
        self._ratios: deque[float] = deque(maxlen=max(1, calibration_window))

        self.model: Any = None
        self.device: Optional[str] = None
        self.fp16 = False
        self.max_depth: Optional[float] = None
        self.last_latency_ms: Optional[float] = None
        self.last_depth_map: Optional[np.ndarray] = None

        self._load_lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._calib_lock = threading.Lock()

    # ------------------------------------------------------------------ loading
    @property
    def loaded(self) -> bool:
        return self.model is not None

    def _load_model(self) -> Any:
        from transformers import AutoModelForDepthEstimation

        return AutoModelForDepthEstimation.from_pretrained(self.model_id, cache_dir=self.cache_dir)

    def load(self) -> "DepthEstimator":
        """Download (first time) and load the model. Lazy, idempotent and thread-safe."""
        if self.model is not None:
            return self
        with self._load_lock:
            if self.model is not None:
                return self
            import torch

            if self.requested_device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"
            else:
                device = self.requested_device
            model = self._load_model()
            model.eval()
            fp16 = bool(self.fp16_requested and str(device).startswith("cuda"))
            model = model.to(device)
            if fp16:
                model = model.half()
            config = getattr(model, "config", None)
            self.max_depth = getattr(config, "max_depth", None)
            self.device, self.fp16 = str(device), fp16
            self.model = model  # publish last: other threads treat non-None as ready
        return self

    def warm_up(self, runs: int = 3, frame_shape: tuple[int, int] = (240, 320)) -> None:
        """Run a few dummy frames so CUDA kernels/cuDNN autotuning happen before live use."""
        dummy = np.zeros((frame_shape[0], frame_shape[1], 3), dtype=np.uint8)
        for _ in range(max(1, runs)):
            self.estimate(dummy)

    # ---------------------------------------------------------------- inference
    def _network_size(self, h: int, w: int) -> tuple[int, int]:
        short = min(h, w)
        def _m14(v: float) -> int:
            return max(14, int(round(v / 14)) * 14)
        return _m14(h * self.input_size / short), _m14(w * self.input_size / short)

    def estimate(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Return an HxW float32 depth map in metres at the original frame size."""
        import torch

        if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
            raise ValueError("estimate() expects an HxWx3 BGR image")
        self.load()
        t0 = time.perf_counter()
        h, w = frame_bgr.shape[:2]
        nh, nw = self._network_size(h, w)

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_CUBIC)
        x = (rgb.astype(np.float32) / 255.0 - _IMAGENET_MEAN) / _IMAGENET_STD
        tensor = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))[None]

        with self._infer_lock, torch.inference_mode():
            tensor = tensor.to(self.device, dtype=torch.float16 if self.fp16 else torch.float32)
            pred = self.model(pixel_values=tensor).predicted_depth  # (1, nh, nw), metres
            if pred.ndim == 3:
                pred = pred[:, None]
            pred = torch.nn.functional.interpolate(
                pred.float(), size=(h, w), mode="bilinear", align_corners=False
            )
            depth = pred[0, 0].cpu().numpy().astype(np.float32, copy=False)

        if self.scale != 1.0:
            depth = depth * np.float32(self.scale)
        self.last_depth_map = depth
        self.last_latency_ms = (time.perf_counter() - t0) * 1000.0
        return depth

    # ------------------------------------------------------------ measurements
    @staticmethod
    def object_distance(
        depth_map: np.ndarray, bbox: Sequence[float], method: str = "lower_center"
    ) -> Optional[float]:
        """Robust distance (metres) of the object inside ``bbox`` = (x1, y1, x2, y2) pixels.

        The box is clipped to the frame; the ``method`` sub-region (see ``_BOX_REGIONS``) is
        sampled, NaN/inf/<=5 cm pixels are dropped and the 30th percentile is returned, so far
        background pixels leaking into the box do not drag the estimate away. Returns None for
        boxes fully outside the frame, degenerate boxes or too few valid pixels. Tiny boxes
        (< 4 px a side) use the whole box instead of a sub-region.
        """
        if method not in _BOX_REGIONS:
            raise ValueError(f"unknown method {method!r}; choose from {sorted(_BOX_REGIONS)}")
        if depth_map is None or depth_map.ndim != 2 or len(bbox) < 4:
            return None
        h, w = depth_map.shape
        bx1, by1, bx2, by2 = (float(v) for v in bbox[:4])
        if not all(np.isfinite([bx1, by1, bx2, by2])):
            return None
        x1, x2 = sorted((bx1, bx2))
        y1, y2 = sorted((by1, by2))
        x1, x2 = int(np.clip(np.floor(x1), 0, w)), int(np.clip(np.ceil(x2), 0, w))
        y1, y2 = int(np.clip(np.floor(y1), 0, h)), int(np.clip(np.ceil(y2), 0, h))
        if x2 <= x1 or y2 <= y1:
            return None
        box = depth_map[y1:y2, x1:x2]
        if min(box.shape) >= 4:
            box = _crop(box, _BOX_REGIONS[method])
        values = _valid(box)
        if values.size == 0 or values.size < min(_MIN_VALID_PIXELS, box.size):
            return None
        return float(np.percentile(values, _OBJECT_PERCENTILE))

    def distances(
        self, frame_bgr: np.ndarray, bboxes: Sequence[Sequence[float]], method: str = "lower_center"
    ) -> list[Optional[float]]:
        """One depth pass for the frame, then a distance (or None) per bbox, in order."""
        if len(bboxes) == 0:
            return []
        depth_map = self.estimate(frame_bgr)
        return [self.object_distance(depth_map, b, method) for b in bboxes]

    @staticmethod
    def nearest_obstacle(depth_map: np.ndarray, region: str = "center") -> Optional[float]:
        """Robust minimum depth (5th percentile, metres) in the lower third of the frame.

        ``region``: "center" (middle third of the columns = walking path), "left", "right" or
        "full". Note the floor itself is in this band, so on open ground the value is the
        floor distance (~1-2 m for a head-mounted camera); alert on values well below that.
        Returns None if the region has no valid depth.
        """
        if region not in _OBSTACLE_REGIONS:
            raise ValueError(f"unknown region {region!r}; choose from {sorted(_OBSTACLE_REGIONS)}")
        if depth_map is None or depth_map.ndim != 2 or depth_map.size == 0:
            return None
        values = _valid(_crop(depth_map, _OBSTACLE_REGIONS[region]))
        if values.size < _MIN_VALID_PIXELS:
            return None
        return float(np.percentile(values, _OBSTACLE_PERCENTILE))

    # --------------------------------------------------------------- calibration
    def calibrate(
        self, measured_cm: Optional[float], depth_map: np.ndarray, region: str = "center"
    ) -> float:
        """Correct ``self.scale`` from a ToF reading of the same scene; returns the new scale.

        ``depth_map`` must come from ``estimate()`` (already multiplied by the current scale).
        Readings outside (0, 2 m] (the ToF range) or an invalid region are ignored. The ratio
        measured / median(region depth) is converted to an absolute scale, the median of the
        last ``calibration_window`` such scales is clamped to [0.5, 2.0], and ``self.scale``
        moves towards it by ``calibration_alpha`` (exponential smoothing).
        """
        if region not in _CALIBRATION_REGIONS:
            raise ValueError(f"unknown region {region!r}; choose from {sorted(_CALIBRATION_REGIONS)}")
        if measured_cm is None or depth_map is None or depth_map.ndim != 2:
            return self.scale
        measured_m = float(measured_cm) / 100.0
        if not np.isfinite(measured_m) or measured_m <= 0 or measured_m > _TOF_MAX_M:
            return self.scale
        values = _valid(_crop(depth_map, _CALIBRATION_REGIONS[region]))
        if values.size < _MIN_VALID_PIXELS:
            return self.scale
        with self._calib_lock:
            self._ratios.append(self.scale * measured_m / float(np.median(values)))
            target = float(np.clip(np.median(self._ratios), _SCALE_MIN, _SCALE_MAX))
            a = self.calibration_alpha
            self.scale = float(np.clip((1 - a) * self.scale + a * target, _SCALE_MIN, _SCALE_MAX))
            return self.scale

    def reset_calibration(self, scale: float = 1.0) -> None:
        with self._calib_lock:
            self._ratios.clear()
            self.scale = float(scale)
