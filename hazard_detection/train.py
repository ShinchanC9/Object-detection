"""Fine-tune YOLOv8n on the unified hazard dataset.

Usage (from the repository root, after ``python -m hazard_detection.dataset``)::

    .venv\\Scripts\\python -m hazard_detection.train            # ~55 min budget on an RTX 3050
    .venv\\Scripts\\python -m hazard_detection.train --hours 0.25 --batch 16

The best checkpoint is copied to ``hazard_detection/models/hazards_yolov8n.pt``.
"""

from __future__ import annotations

import argparse
import random
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics.data.dataset import YOLODataset
from ultralytics.models.yolo.detect import DetectionTrainer

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent
DATA_YAML = PACKAGE_DIR / "data" / "hazards" / "data.yaml"
RUNS_DIR = PACKAGE_DIR / "runs"
MODEL_OUT = PACKAGE_DIR / "models" / "hazards_yolov8n.pt"


class WearableDegrade:
    """Simulate a low-quality wearable camera (ESP32-CAM GC2145, 320x240, ~5 FPS).

    Applied with probability ``p`` to the training image only (boxes are unchanged):
    low-resolution resampling, motion/defocus blur, low light + sensor noise, JPEG artefacts.
    """

    def __init__(self, p: float = 0.5) -> None:
        self.p = p

    def __call__(self, labels: dict) -> dict:
        if random.random() >= self.p:
            return labels
        img = labels["img"]
        h, w = img.shape[:2]
        if random.random() < 0.5:  # sensor resolution: down to ~320x240 and back
            s = random.uniform(0.35, 0.7)
            small = cv2.resize(img, (max(16, int(w * s)), max(16, int(h * s))), interpolation=cv2.INTER_AREA)
            img = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        if random.random() < 0.4:  # walking motion blur or defocus
            k = random.choice((3, 5, 7))
            if random.random() < 0.5:
                kernel = np.zeros((k, k), np.float32)
                kernel[k // 2, :] = 1.0 / k
                if random.random() < 0.5:
                    kernel = kernel.T
                img = cv2.filter2D(img, -1, kernel)
            else:
                img = cv2.GaussianBlur(img, (k, k), 0)
        if random.random() < 0.4:  # low light: gamma darken + shot noise
            gamma = random.uniform(1.4, 2.5)
            lut = (np.linspace(0, 1, 256) ** gamma * 255).astype(np.uint8)
            img = cv2.LUT(img, lut)
            noise = np.random.normal(0, random.uniform(3, 10), img.shape).astype(np.float32)
            img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        if random.random() < 0.5:  # MJPEG compression from the ESP32 stream
            ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, random.randint(15, 60)])
            if ok:
                img = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        labels["img"] = np.ascontiguousarray(img)
        return labels


class HazardYOLODataset(YOLODataset):
    """YOLODataset whose train transforms end with ``WearableDegrade`` (survives close_mosaic)."""

    def build_transforms(self, hyp=None):
        transforms = super().build_transforms(hyp)
        if self.augment:
            transforms.insert(len(transforms.transforms) - 1, WearableDegrade(p=0.5))  # before Format
        return transforms


class HazardTrainer(DetectionTrainer):
    def build_dataset(self, img_path, mode="train", batch=None):
        dataset = super().build_dataset(img_path, mode, batch)
        if mode == "train":
            dataset.__class__ = HazardYOLODataset  # module-level class: picklable for spawn workers
            dataset.transforms = dataset.build_transforms(hyp=self.args)
        return dataset


def train(data: Path = DATA_YAML, model: str = str(REPO_ROOT / "yolov8n.pt"), imgsz: int = 416,
          batch: int = 32, hours: float = 0.9, epochs: int = 80, workers: int = 6, name: str = "hazards") -> Path:
    from ultralytics import YOLO

    if not Path(data).exists():
        raise FileNotFoundError(f"{data} not found. Build it first: python -m hazard_detection.dataset")
    start = time.time()
    yolo = YOLO(model)
    yolo.train(
        trainer=HazardTrainer,
        data=str(data), imgsz=imgsz, batch=batch, epochs=epochs, time=hours, patience=100,
        device=0, workers=workers, project=str(RUNS_DIR), name=name, exist_ok=True,
        optimizer="AdamW", lr0=0.002, cos_lr=True, close_mosaic=5, seed=0, deterministic=False,
        # geometric/colour augmentation suited to a head-worn, low-light camera
        hsv_h=0.015, hsv_s=0.6, hsv_v=0.5, degrees=5.0, translate=0.1, scale=0.5, shear=2.0,
        fliplr=0.5, mosaic=1.0, mixup=0.05, plots=True, amp=True,
    )
    best = Path(yolo.trainer.best)
    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, MODEL_OUT)
    print(f"[train] wall time {(time.time() - start) / 60:.1f} min; best weights -> {MODEL_OUT}")
    return MODEL_OUT


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=DATA_YAML)
    p.add_argument("--model", default=str(REPO_ROOT / "yolov8n.pt"))
    p.add_argument("--imgsz", type=int, default=416)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--hours", type=float, default=0.9, help="wall-clock training budget (ultralytics `time`)")
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--name", default="hazards")
    a = p.parse_args()
    train(a.data, a.model, a.imgsz, a.batch, a.hours, a.epochs, a.workers, a.name)


if __name__ == "__main__":
    main()
