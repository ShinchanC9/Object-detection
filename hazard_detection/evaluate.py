"""Evaluate the hazard model: mAP on the val split + FP16 latency on ESP32-CAM-sized frames.

Usage (from the repository root)::

    .venv\\Scripts\\python -m hazard_detection.evaluate

Writes ``hazard_detection/reports/metrics.json`` (small, committable).
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
DATA_YAML = PACKAGE_DIR / "data" / "hazards" / "data.yaml"
MODEL = PACKAGE_DIR / "models" / "hazards_yolov8n.pt"
METRICS_PATH = PACKAGE_DIR / "reports" / "metrics.json"


def accuracy(model_path: Path, data: Path, imgsz: int) -> dict:
    from ultralytics import YOLO

    m = YOLO(str(model_path)).val(data=str(data), imgsz=imgsz, batch=32, half=True, device=0,
                                  split="val", plots=False, verbose=False, workers=4)
    per_class = {}
    for i, cls in enumerate(m.box.ap_class_index):
        name = m.names[int(cls)]
        p, r, ap50, ap = m.box.class_result(i)
        per_class[name] = {"precision": round(float(p), 4), "recall": round(float(r), 4),
                           "mAP50": round(float(ap50), 4), "mAP50-95": round(float(ap), 4),
                           "val_images": int(m.nt_per_image[int(cls)]), "val_boxes": int(m.nt_per_class[int(cls)])}
    return {
        "imgsz": imgsz,
        "precision": round(float(m.box.mp), 4), "recall": round(float(m.box.mr), 4),
        "mAP50": round(float(m.box.map50), 4), "mAP50-95": round(float(m.box.map), 4),
        "per_class": per_class,
    }


def latency(model_path: Path, frames_dir: Path, imgsz: int, n: int = 200, warmup: int = 20) -> dict:
    """End-to-end ``predict`` time (preprocess + FP16 inference + NMS) on 320x240 frames."""
    import cv2
    import torch
    from ultralytics import YOLO

    model = YOLO(str(model_path))
    paths = sorted(frames_dir.glob("*.jpg"))[:n]
    frames = [cv2.resize(cv2.imread(str(p)), (320, 240), interpolation=cv2.INTER_AREA) for p in paths]
    for f in frames[:warmup]:
        model.predict(f, imgsz=imgsz, half=True, device=0, conf=0.4, verbose=False)
    times = []
    for f in frames:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        model.predict(f, imgsz=imgsz, half=True, device=0, conf=0.4, verbose=False)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    return {"imgsz": imgsz, "frames": len(times), "warmup_frames": warmup, "input": "320x240 BGR (val images resized)",
            "precision": "FP16", "device": torch.cuda.get_device_name(0),
            "mean_ms": round(statistics.mean(times), 2), "median_ms": round(statistics.median(times), 2),
            "p95_ms": round(times[int(0.95 * (len(times) - 1))], 2), "fps_mean": round(1000 / statistics.mean(times), 1)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, default=MODEL)
    p.add_argument("--data", type=Path, default=DATA_YAML)
    p.add_argument("--frames", type=int, default=200)
    a = p.parse_args()
    if not a.model.exists():
        raise FileNotFoundError(f"{a.model} missing; run python -m hazard_detection.train first")
    val_dir = a.data.parent / "images" / "val"
    metrics = {
        "model": a.model.name,
        "accuracy_val": {str(s): accuracy(a.model, a.data, s) for s in (416, 320)},
        "latency": {str(s): latency(a.model, val_dir, s, n=a.frames) for s in (320, 416)},
    }
    summary = PACKAGE_DIR / "reports" / "dataset_summary.json"
    if summary.exists():
        metrics["dataset_balance"] = json.loads(summary.read_text(encoding="utf-8"))["balance"]
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
