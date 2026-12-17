"""Run live ESP32-CAM object detection and tracking."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

import cv2

from .camera import ESP32Camera
from .detector import ObjectDetector


def parse_source(value: str) -> str | int:
    """Convert numeric camera strings to webcam indexes; keep URLs as strings."""
    return int(value) if value.isdigit() else value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ESP32-CAM YOLOv8n + ByteTrack demo")
    parser.add_argument(
        "--source",
        default="",
        help="ESP32-CAM stream URL (for example http://192.168.1.50:81/stream), or webcam index",
    )
    parser.add_argument("--model", default="yolov8n.pt", help="YOLO weights (default: yolov8n.pt)")
    parser.add_argument("--conf", type=float, default=0.35, help="Detection confidence threshold")
    parser.add_argument("--imgsz", type=int, default=640, help="YOLO inference image size")
    parser.add_argument("--max-width", type=int, default=640, help="Resize frames to this maximum width")
    parser.add_argument(
        "--process-every", type=int, default=1,
        help="Run detection on every Nth frame (1 is best for tracking accuracy)",
    )
    parser.add_argument("--device", default="auto", help="auto, cpu, mps, or 0 for first CUDA GPU")
    parser.add_argument("--jsonl", default="", help="Optional path for per-frame JSONL detections")
    parser.add_argument("--report", default="", help="Optional path for final performance JSON")
    parser.add_argument("--headless", action="store_true", help="Run without an OpenCV display window")
    args = parser.parse_args()

    if not args.source:
        parser.error("provide --source with your ESP32-CAM stream URL")
    if args.process_every < 1:
        parser.error("--process-every must be at least 1")
    if args.max_width < 0:
        parser.error("--max-width cannot be negative")
    return args


def write_json(path: str, data: dict[str, Any]) -> None:
    if not path:
        return
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"[report] Saved: {output}")


def main() -> None:
    args = parse_args()
    source = parse_source(args.source)
    detector = ObjectDetector(
        model_path=args.model,
        confidence=args.conf,
        image_size=args.imgsz,
        device=args.device,
    )

    jsonl_file = None
    if args.jsonl:
        jsonl_path = Path(args.jsonl)
        jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        jsonl_file = jsonl_path.open("a", encoding="utf-8")

    inference_times: list[float] = []
    captured_frames = 0
    processed_frames = 0
    skipped_frames = 0
    fps_ema = 0.0
    started = time.perf_counter()
    last_processed_at = started

    print("[run] Press Q or Esc in the video window to stop.")
    print("[run] New tracked objects are printed once per track ID.")

    try:
        with ESP32Camera(
            source=source,
            max_width=args.max_width,
        ) as camera:
            while True:
                frame = camera.read()
                if frame is None:
                    if not args.headless:
                        key = cv2.waitKey(1) & 0xFF
                        if key in (ord("q"), 27):
                            break
                    continue

                captured_frames += 1
                if (captured_frames - 1) % args.process_every != 0:
                    skipped_frames += 1
                    continue

                structured, annotated = detector.process_frame(frame)
                processed_frames += 1
                inference_times.append(structured["inference_ms"])

                now = time.perf_counter()
                instant_fps = 1.0 / max(now - last_processed_at, 1e-9)
                fps_ema = instant_fps if fps_ema == 0.0 else (0.85 * fps_ema + 0.15 * instant_fps)
                last_processed_at = now
                structured["fps"] = round(fps_ema, 2)

                for obj in structured["objects"]:
                    if obj["is_new"]:
                        track = f"#{obj['track_id']}" if obj["track_id"] is not None else "(untracked)"
                        print(
                            f"[new] {obj['class_name']} {track} "
                            f"confidence={obj['confidence']:.2f}"
                        )

                if jsonl_file is not None:
                    jsonl_file.write(json.dumps(structured) + "\n")
                    jsonl_file.flush()

                if not args.headless:
                    cv2.putText(
                        annotated,
                        f"FPS: {fps_ema:.1f} | Objects: {len(structured['objects'])}",
                        (12, 28),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2,
                        cv2.LINE_AA,
                    )
                    cv2.imshow("ESP32-CAM | YOLOv8n + ByteTrack", annotated)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        break
    except KeyboardInterrupt:
        print("\n[run] Stopped by user.")
    finally:
        if jsonl_file is not None:
            jsonl_file.close()
        if not args.headless:
            cv2.destroyAllWindows()

        elapsed = max(time.perf_counter() - started, 1e-9)
        avg_inference_ms = statistics.mean(inference_times) if inference_times else 0.0
        report = {
            "runtime_seconds": round(elapsed, 2),
            "captured_frames": captured_frames,
            "processed_frames": processed_frames,
            "skipped_frames": skipped_frames,
            "average_runtime_fps": round(processed_frames / elapsed, 2),
            "average_inference_ms": round(avg_inference_ms, 2),
            "inference_only_fps_estimate": round(1000.0 / avg_inference_ms, 2)
            if avg_inference_ms > 0 else 0.0,
            "device": detector.device,
            "model": args.model,
            "tracker": "ByteTrack",
        }
        print("\n[performance] " + json.dumps(report, indent=2))
        write_json(args.report, report)


if __name__ == "__main__":
    main()
