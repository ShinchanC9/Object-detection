"""Live ESP32-CAM -> OCR interactive runner (Member 1 camera + Member 3 OCR).

Connects to the working ESP32 camera stream without modifying any camera files.
Controls in the live window:
  [SPACE] / [C] : Capture VGA snapshot (or current frame) and run OCR
  [L]           : Large-board tiled OCR (for big multi-column notice boards)
  [B]           : Burst capture (5 frames -> pick sharpest -> OCR)
  [A]           : Toggle Auto-OCR every 4s on sharp frames
  [Q]           : Quit
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import cv2
import numpy as np

OCR_PROJECT_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = OCR_PROJECT_ROOT.parent
for p in (str(OCR_PROJECT_ROOT), str(WORKSPACE_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from camera.stream import DEFAULT_STREAM_URL, ESP32CameraStream  # noqa: E402
from config import REPORTS_DIR  # noqa: E402
from ocr.preprocessing import score_frame_quality  # noqa: E402
from ocr.text_reader import TextReader  # noqa: E402


def _run_and_display_ocr(
    reader: TextReader,
    frame: np.ndarray,
    large_board: bool = False,
    save_annotated: bool = True,
) -> dict[str, Any]:
    if large_board:
        result = reader.read_large_board(frame, grid=(2, 2), preprocess_mode="clahe")
    else:
        result = reader.read_text_detailed(frame, preprocess_mode="auto")

    voice_json = {"text": result["text"], "confidence": result["confidence"]}
    print("\n--- OCR Result ---")
    print(json.dumps(voice_json, indent=2, ensure_ascii=False))
    print(
        f"Mode: {result['preprocess_mode']} | Regions: {len(result['regions'])} "
        f"| Latency: {result['latency_ms']} ms"
    )
    if result["lines"]:
        print("Lines:")
        for idx, line in enumerate(result["lines"], start=1):
            print(f"  {idx}. {line}")

    annotated = reader.draw_annotations(frame, result)
    cv2.imshow("OCR Result (Annotated)", annotated)

    if save_annotated:
        out_dir = REPORTS_DIR / "outputs"
        out_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_dir / "live_ocr_latest.png"), annotated)

    return result


def _grab_best_snapshot(cam: ESP32CameraStream, fallback_frame: np.ndarray) -> np.ndarray:
    try:
        snap = cam.capture_ocr_frame("vga")
        if snap is not None and snap.size > 0:
            return snap
    except Exception:
        pass
    return fallback_frame


def run_live_ocr(stream_url: str, languages: list[str], auto_interval: float = 4.0) -> None:
    print(f"Loading EasyOCR model for languages={languages} ...")
    reader = TextReader(languages=languages)
    reader.load_model()
    print("EasyOCR model ready!")
    print(f"Connecting to ESP32 stream: {stream_url}")
    print("Keys: [SPACE/c] OCR  [l] Large-Board OCR  [b] Burst OCR  [a] Auto-OCR  [q] Quit")

    window_name = "SmartSpectacles - Live OCR"
    auto_mode = False
    last_auto_ts = 0.0
    last_text_preview = ""

    with ESP32CameraStream(stream_url=stream_url, connect_timeout=3.0) as cam:
        last_id = 0
        latest_frame: np.ndarray | None = None

        while True:
            ok, frame, last_id = cam.read_new(last_id, timeout=0.05)
            if ok and frame is not None:
                latest_frame = frame

            if latest_frame is not None and cam.is_connected:
                display = latest_frame.copy()
                quality = score_frame_quality(display)
                q_color = (0, 220, 0) if quality.is_suitable else (0, 165, 255)
                q_label = "SHARP" if quality.is_suitable else quality.reason.upper()

                header = f"{display.shape[1]}x{display.shape[0]} | {cam.fps:.1f} FPS | {q_label}"
                if auto_mode:
                    header += " | AUTO:ON"
                cv2.putText(display, header, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, q_color, 2)

                if last_text_preview:
                    h = display.shape[0]
                    cv2.rectangle(display, (0, h - 32), (display.shape[1], h), (20, 20, 20), -1)
                    cv2.putText(
                        display,
                        last_text_preview[:55],
                        (8, h - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (255, 255, 255),
                        1,
                    )

                cv2.imshow(window_name, display)

                if (
                    auto_mode
                    and quality.is_suitable
                    and (time.monotonic() - last_auto_ts) >= auto_interval
                ):
                    last_auto_ts = time.monotonic()
                    snap = _grab_best_snapshot(cam, latest_frame)
                    res = _run_and_display_ocr(reader, snap, large_board=False)
                    last_text_preview = res["text"] or "(no text)"
            else:
                blank = np.zeros((240, 460, 3), dtype=np.uint8)
                cv2.putText(
                    blank,
                    f"Waiting for stream... ({cam.last_error or 'connecting'})",
                    (10, 115),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (0, 180, 255),
                    1,
                )
                cv2.imshow(window_name, blank)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                break

            if latest_frame is None:
                continue

            if key in (ord(" "), ord("c")):
                print("\nCapturing VGA snapshot for OCR...")
                snap = _grab_best_snapshot(cam, latest_frame)
                res = _run_and_display_ocr(reader, snap, large_board=False)
                last_text_preview = res["text"] or "(no text)"
            elif key == ord("l"):
                print("\nCapturing VGA snapshot for Large-Board tiled OCR...")
                snap = _grab_best_snapshot(cam, latest_frame)
                res = _run_and_display_ocr(reader, snap, large_board=True)
                last_text_preview = res["text"] or "(no text)"
            elif key == ord("b"):
                print("\nCapturing 5-frame burst from live stream...")
                burst: list[np.ndarray] = []
                burst_id = last_id
                deadline = time.monotonic() + 2.5
                while len(burst) < 5 and time.monotonic() < deadline:
                    got, bframe, burst_id = cam.read_new(burst_id, timeout=0.5)
                    if got and bframe is not None:
                        burst.append(bframe)
                if burst:
                    best, bq = reader.select_suitable_frame(burst)
                    print(f"Best burst frame: score={bq.overall_score} ({bq.reason})")
                    res = _run_and_display_ocr(reader, best, large_board=False)
                    last_text_preview = res["text"] or "(no text)"
            elif key == ord("a"):
                auto_mode = not auto_mode
                last_auto_ts = 0.0
                print(f"\nAuto-OCR mode: {'ON' if auto_mode else 'OFF'}")

    cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Live ESP32-CAM + EasyOCR Interactive Runner")
    parser.add_argument("--url", default=DEFAULT_STREAM_URL, help="ESP32 MJPEG stream URL")
    parser.add_argument("--lang", default="en", help="Comma-separated languages (e.g. en or kn,en)")
    parser.add_argument("--image", type=Path, default=None, help="Optional single image test")
    parser.add_argument("--pdf", type=Path, default=None, help="Optional PDF file test")
    parser.add_argument("--large-board", action="store_true", help="Use 2x2 tiled OCR on --image")
    args = parser.parse_args()

    languages = [item.strip() for item in args.lang.split(",") if item.strip()]
    if args.pdf is not None:
        reader = TextReader(languages=languages)
        res = reader.read_pdf(args.pdf)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return

    if args.image is not None:
        reader = TextReader(languages=languages)
        img = cv2.imread(str(args.image))
        if img is None:
            raise FileNotFoundError(f"Could not read image: {args.image}")
        _run_and_display_ocr(reader, img, large_board=args.large_board)
        print("Press any key in the OCR Result window to close...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        return

    run_live_ocr(args.url, languages)


if __name__ == "__main__":
    main()
