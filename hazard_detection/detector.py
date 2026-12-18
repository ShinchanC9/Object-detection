"""Runtime wrapper for the fine-tuned hazard detector (stairs, pothole, door, pole)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from hazard_detection.classes import spoken_label

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "models" / "hazards_yolov8n.pt"
TRAIN_HINT = (
    "Build the dataset and train the model from the repository root:\n"
    "  .venv\\Scripts\\python -m hazard_detection.dataset\n"
    "  .venv\\Scripts\\python -m hazard_detection.train"
)


class HazardDetector:
    """Detect pedestrian hazards in BGR frames.

    ``detect(frame_bgr)`` returns ``[{"label", "confidence", "bbox", "track_id", "hazard"}]``
    with ``bbox`` as ``[x1, y1, x2, y2]`` floats in input-frame pixels.
    The model loads lazily on the first ``detect`` (or an explicit ``load_model``).
    """

    def __init__(self, model_path: str | Path = DEFAULT_MODEL_PATH, conf_threshold: float = 0.4,
                 imgsz: int = 416, device: str = "auto") -> None:
        if not 0.0 <= conf_threshold <= 1.0:
            raise ValueError("conf_threshold must be between 0.0 and 1.0")
        self.model_path = Path(model_path)
        self.conf_threshold = conf_threshold
        self.imgsz = imgsz
        self.requested_device = device
        self.device: Optional[str] = None
        self.half = False
        self.model: Any = None

    @staticmethod
    def _resolve_device(requested: str) -> str:
        import torch

        if requested != "auto":
            return requested
        return "0" if torch.cuda.is_available() else "cpu"

    def load_model(self) -> "HazardDetector":
        if self.model is not None:
            return self
        if not self.model_path.exists():
            raise FileNotFoundError(f"Hazard model weights not found at {self.model_path}.\n{TRAIN_HINT}")
        from ultralytics import YOLO

        self.device = self._resolve_device(self.requested_device)
        self.half = self.device not in ("cpu", "mps")  # FP16 on CUDA only
        self.model = YOLO(str(self.model_path))
        return self

    load = load_model

    def detect(self, frame_bgr) -> list[dict]:
        self.load_model()
        result = self.model.predict(frame_bgr, imgsz=self.imgsz, conf=self.conf_threshold,
                                    device=self.device, half=self.half, verbose=False)[0]
        names = result.names
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []
        xyxy = boxes.xyxy.tolist()
        confs = boxes.conf.tolist()
        classes = boxes.cls.tolist()
        return [
            {
                "label": spoken_label(str(names[int(c)])),
                "confidence": float(s),
                "bbox": [float(v) for v in box],
                "track_id": None,
                "hazard": True,
            }
            for box, s, c in zip(xyxy, confs, classes)
        ]
