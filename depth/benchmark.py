"""Benchmark the depth module on the real GPU and sanity-check its metric output.

Usage (from the repo root):
    .venv\\Scripts\\python -m depth.benchmark            # full run, writes depth/reports/benchmark.json
    .venv\\Scripts\\python -m depth.benchmark --runs 20  # quick run

Latency is end-to-end ``DepthEstimator.estimate()`` on a 320x240 BGR frame (preprocess, forward,
upsample to 320x240, copy to CPU), i.e. what the app pays per frame. Accuracy has no ground
truth: it reports YOLO-box distances on real photos/frames against plausible ranges.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any, Optional
import urllib.request

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("HF_HOME", str(PROJECT_ROOT / ".cache" / "huggingface"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from depth.estimator import (  # noqa: E402
    DEFAULT_INPUT_SIZE,
    INDOOR_MODEL_ID,
    OUTDOOR_MODEL_ID,
    DepthEstimator,
)

ESP32_CAPTURE_URL = "http://192.168.4.1/capture"
YOLO_WEIGHTS = PROJECT_ROOT / "detection" / "models" / "yolov8n.pt"
REPORT_PATH = Path(__file__).resolve().parent / "reports" / "benchmark.json"
FRAME_W, FRAME_H = 320, 240


def _fit_320x240(img: np.ndarray) -> np.ndarray:
    """Resize like the ESP32 stream would see it: centre-crop to 4:3, then 320x240."""
    h, w = img.shape[:2]
    if w / h > 4 / 3:
        nw = int(h * 4 / 3)
        img = img[:, (w - nw) // 2:(w - nw) // 2 + nw]
    else:
        nh = int(w * 3 / 4)
        img = img[(h - nh) // 2:(h - nh) // 2 + nh]
    return cv2.resize(img, (FRAME_W, FRAME_H), interpolation=cv2.INTER_AREA)


def _esp32_frames(n: int) -> list[np.ndarray]:
    frames = []
    for _ in range(n):
        try:
            with urllib.request.urlopen(ESP32_CAPTURE_URL, timeout=3) as r:
                buf = np.frombuffer(r.read(), dtype=np.uint8)
        except OSError:
            return frames
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img is not None:
            frames.append(_fit_320x240(img))
    return frames


def _webcam_frames(n: int) -> list[np.ndarray]:
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    frames = []
    try:
        for _ in range(15):  # let auto-exposure settle
            cap.read()
        for _ in range(n):
            ok, img = cap.read()
            if ok and img is not None:
                frames.append(_fit_320x240(img))
            time.sleep(0.2)
    finally:
        cap.release()
    return frames


def _asset_images() -> dict[str, np.ndarray]:
    import ultralytics

    assets = Path(ultralytics.__file__).resolve().parent / "assets"
    out = {}
    for name in ("bus.jpg", "zidane.jpg"):
        img = cv2.imread(str(assets / name))
        if img is not None:
            out[name] = _fit_320x240(img)
    return out


def _gpu_status() -> Optional[str]:
    try:
        return subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu",
             "--format=csv,noheader"], capture_output=True, text=True, timeout=10,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _time_config(est: DepthEstimator, frame: np.ndarray, warmup: int, runs: int) -> dict[str, Any]:
    for _ in range(warmup):
        est.estimate(frame)
    cuda = est.device.startswith("cuda")
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(runs):
        est.estimate(frame)  # ends with a .cpu() copy, so the GPU work is finished
        times.append(est.last_latency_ms)
    arr = np.asarray(times)
    nh, nw = est._network_size(FRAME_H, FRAME_W)
    return {
        "input_size": est.input_size,
        "network_input_hw": [nh, nw],
        "fp16": est.fp16,
        "runs": runs,
        "warmup": warmup,
        "median_ms": round(float(np.median(arr)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "mean_ms": round(float(arr.mean()), 2),
        "vram_peak_allocated_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1) if cuda else None,
        "vram_peak_reserved_mb": round(torch.cuda.max_memory_reserved() / 2**20, 1) if cuda else None,
    }


def _scene_report(est: DepthEstimator, yolo: Any, frame: np.ndarray) -> dict[str, Any]:
    depth = est.estimate(frame)
    res = yolo.predict(frame, imgsz=320, conf=0.35, verbose=False)[0]
    objects = []
    for box, cls in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.cls.cpu().numpy()):
        d = est.object_distance(depth, box.tolist())
        objects.append({
            "label": res.names[int(cls)],
            "bbox": [int(v) for v in box],
            "distance_m": None if d is None else round(d, 2),
        })
    obstacle = est.nearest_obstacle(depth)
    return {
        "depth_p5_m": round(float(np.percentile(depth, 5)), 2),
        "depth_median_m": round(float(np.median(depth)), 2),
        "depth_p95_m": round(float(np.percentile(depth, 95)), 2),
        "nearest_obstacle_center_m": None if obstacle is None else round(obstacle, 2),
        "objects": objects,
    }


def _size_sensitivity(est: DepthEstimator, yolo: Any, frame: np.ndarray, sizes: list[int]) -> dict[str, Any]:
    """Same frame at every input size: median depth ratio vs the largest size + box distances."""
    original = est.input_size
    res = yolo.predict(frame, imgsz=320, conf=0.35, verbose=False)[0]
    boxes = res.boxes.xyxy.cpu().numpy().tolist()
    labels = [res.names[int(c)] for c in res.boxes.cls.cpu().numpy()]
    maps = {}
    for s in sizes:
        est.input_size = s
        maps[s] = est.estimate(frame)
    est.input_size = original
    ref = maps[max(sizes)]
    out: dict[str, Any] = {"labels": labels}
    for s, m in maps.items():
        dists = [est.object_distance(m, b) for b in boxes]
        out[str(s)] = {
            "median_depth_ratio_vs_largest": round(float(np.median(m / np.maximum(ref, 1e-3))), 3),
            "object_distances_m": [None if d is None else round(d, 2) for d in dists],
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--sizes", type=int, nargs="+", default=[252, 308, 364, 518])
    parser.add_argument("--out", type=Path, default=REPORT_PATH)
    args = parser.parse_args()

    from ultralytics import YOLO

    sources: dict[str, str] = {}
    live = _esp32_frames(3)
    sources["esp32_cam"] = f"{len(live)} frames" if live else f"not reachable at {ESP32_CAPTURE_URL}"
    live_name = "esp32"
    if not live:
        live = _webcam_frames(3)
        live_name = "webcam0"
        sources["webcam0"] = f"{len(live)} frames (640x480 centre-cropped to 320x240)" if live else "unavailable"
    assets = _asset_images()
    sources["ultralytics_assets"] = sorted(assets)
    timing_frame = live[0] if live else next(iter(assets.values()))

    yolo = YOLO(str(YOLO_WEIGHTS))
    report: dict[str, Any] = {
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "host": {
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "gpu_status_at_start": _gpu_status(),
            "torch": torch.__version__,
            "python": platform.python_version(),
        },
        "frame_size": [FRAME_W, FRAME_H],
        "latency_method": (
            f"end-to-end DepthEstimator.estimate() on one {FRAME_W}x{FRAME_H} BGR frame from "
            f"{live_name if live else 'assets'}: {args.warmup} warm-up runs, then {args.runs} timed runs "
            "per config (perf_counter; includes preprocessing, forward, upsampling, GPU->CPU copy)"
        ),
        "sources": sources,
        "ground_truth": (
            "none measured. Webcam scenes show the user seated at the laptop (typical distance "
            "0.5-0.8 m, assumed); bus.jpg/zidane.jpg are real photos with unknown true distances."
        ),
        "default_input_size": DEFAULT_INPUT_SIZE,
        "models": {},
    }

    for model_id in (INDOOR_MODEL_ID, OUTDOOR_MODEL_ID):
        entry: dict[str, Any] = {"latency": []}
        for fp16 in (True, False):
            est = DepthEstimator(model_id, fp16=fp16).load()
            entry["max_depth_m"] = est.max_depth
            for size in args.sizes:
                est.input_size = size
                row = _time_config(est, timing_frame, args.warmup, args.runs)
                print(model_id.split("/")[-1], row, flush=True)
                entry["latency"].append(row)
            if fp16:
                est.input_size = DEFAULT_INPUT_SIZE
                scenes = {f"{live_name}_{i}": f for i, f in enumerate(live)}
                scenes.update(assets)
                entry["scenes_at_default_size"] = {k: _scene_report(est, yolo, f) for k, f in scenes.items()}
                entry["input_size_sensitivity"] = _size_sensitivity(est, yolo, timing_frame, args.sizes)
            del est
            torch.cuda.empty_cache()
        report["models"][model_id] = entry
    report["host"]["gpu_status_at_end"] = _gpu_status()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
