"""YOLOv8n object detection with persistent ByteTrack IDs."""

from __future__ import annotations

from datetime import datetime, timezone
from time import perf_counter
from typing import Any

import torch
from ultralytics import YOLO


class ObjectDetector:
    """Detect and track COCO objects in successive OpenCV frames.

    ``process_frame`` returns a JSON-serializable result dictionary and an
    annotated BGR image. Track IDs are preserved by ByteTrack between calls.
    """

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        confidence: float = 0.35,
        image_size: int = 640,
        device: str = "auto",
    ) -> None:
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("confidence must be between 0.0 and 1.0")
        if image_size < 32:
            raise ValueError("image_size must be at least 32")

        self.confidence = confidence
        self.image_size = image_size
        self.device = self._resolve_device(device)
        self.use_half = self.device == "0" and torch.cuda.is_available()

        if self.device == "0":
            torch.backends.cudnn.benchmark = True
            gpu_name = torch.cuda.get_device_name(0)
            print(f"[model] CUDA GPU: {gpu_name}")
        else:
            print(f"[model] Device: {self.device}")

        print(f"[model] Loading {model_path} (first run may download the weights)...")
        self.model = YOLO(model_path)
        self._announced_tracks: set[tuple[int, int]] = set()

    @staticmethod
    def _resolve_device(requested: str) -> str:
        if requested != "auto":
            if requested == "0" and not torch.cuda.is_available():
                raise RuntimeError("CUDA device 0 was requested, but PyTorch cannot access CUDA.")
            return requested
        if torch.cuda.is_available():
            return "0"
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return "mps"
        return "cpu"

    def process_frame(self, frame: Any) -> tuple[dict[str, Any], Any]:
        """Run YOLO + ByteTrack and return structured detections and overlay."""
        started = perf_counter()
        results = self.model.track(
            source=frame,
            persist=True,
            tracker="bytetrack.yaml",
            conf=self.confidence,
            imgsz=self.image_size,
            device=self.device,
            half=self.use_half,
            verbose=False,
        )
        inference_ms = (perf_counter() - started) * 1000.0
        result = results[0]
        boxes = result.boxes
        detections: list[dict[str, Any]] = []

        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.cpu().tolist()
            confidences = boxes.conf.cpu().tolist()
            class_ids = boxes.cls.int().cpu().tolist()
            track_ids = boxes.id.int().cpu().tolist() if boxes.id is not None else [None] * len(boxes)
            names = result.names

            for coordinates, score, class_id, track_id in zip(
                xyxy, confidences, class_ids, track_ids
            ):
                track_key = (int(class_id), int(track_id)) if track_id is not None else None
                is_new = track_key is not None and track_key not in self._announced_tracks
                if is_new and track_key is not None:
                    self._announced_tracks.add(track_key)

                detections.append(
                    {
                        "class_id": int(class_id),
                        "class_name": str(names[int(class_id)]),
                        "confidence": round(float(score), 4),
                        "bbox_xyxy": [round(float(value), 1) for value in coordinates],
                        "track_id": int(track_id) if track_id is not None else None,
                        "is_new": bool(is_new),
                    }
                )

        structured = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "device": self.device,
            "inference_ms": round(inference_ms, 2),
            "frame_width": int(frame.shape[1]),
            "frame_height": int(frame.shape[0]),
            "objects": detections,
        }
        return structured, result.plot()
