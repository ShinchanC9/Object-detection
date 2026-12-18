"""Launcher for AI Smart Spectacles.

Live mode runs the integrated app (integration/main.py): Member 1 camera + ToF sensors,
Member 2 YOLOv8+ByteTrack (direction/approaching), Member 3 OCR, and Member 4's voice
system (priority alerts, interruption, proximity beeps, pre-rendered phrases).
``--image``, ``--pdf`` and ``--test`` run the single-shot tools below; ``--simple`` runs the
earlier single-loop viewer.

Live keyboard controls:
  [1] Camera   [2] Detect   [Space] Read Text (OCR)   [l] Large-Board OCR
  [a] Auto-OCR [v] Voice On/Off   [q] Quit
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Optional
from urllib.parse import urlparse
from urllib.request import urlopen

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
OCR_PROJECT_ROOT = (
    PROJECT_ROOT / "Object-detection"
    if (PROJECT_ROOT / "Object-detection" / "ocr").exists()
    else PROJECT_ROOT
)
for p in (str(PROJECT_ROOT), str(OCR_PROJECT_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from audio.speech import AlertPriority, VoiceAssistant  # noqa: E402
from camera.stream import DEFAULT_STREAM_URL, ESP32CameraStream  # noqa: E402
from config import REPORTS_DIR  # noqa: E402
from detection.object_detection import ObjectDetector  # noqa: E402
from ocr.text_reader import TextReader  # noqa: E402
from sensors.tof_sensor import DistanceReading, ToFSensorReader  # noqa: E402


MODE_NAMES = {
    1: "CAMERA",
    2: "DETECT",
    3: "OCR",
}


class SimpleSpectaclesApp:
    """Unified controller for Detection (Member 2), OCR (Member 3), Sensors (Member 1), and TTS (Member 4)."""

    def __init__(
        self,
        languages: tuple[str, ...] = ("en",),
        conf_threshold: float = 0.35,
        imgsz: int = 320,
        voice_enabled: bool = True,
        dry_run_voice: bool = False,
        tof_reader: Optional[ToFSensorReader] = None,
    ) -> None:
        self.detector = ObjectDetector(conf_threshold=conf_threshold, imgsz=imgsz)
        self.languages = list(languages)
        self._ocr_reader: Optional[TextReader] = None
        self.voice = VoiceAssistant(
            dry_run=dry_run_voice,
            on_speak=lambda msg, prio: print(f"[VOICE] {msg}"),
        )
        self.voice.enabled = bool(voice_enabled)
        self.tof_reader = tof_reader

    def get_ocr_reader(self) -> TextReader:
        """Lazy-load EasyOCR only when OCR is actually requested."""
        if self._ocr_reader is None:
            print("Loading EasyOCR (first time only)...")
            self._ocr_reader = TextReader(languages=self.languages)
            self._ocr_reader.load_model()
        return self._ocr_reader

    def process_alerts(
        self,
        det_res: dict[str, Any],
        tof: Optional[DistanceReading] = None,
    ) -> list[str]:
        """Prioritize ToF hazards, approaching/near objects, and low-light warnings for TTS."""
        triggered: list[str] = []

        if tof is not None and tof.min_valid_cm is not None and tof.min_valid_cm < 80:
            dir_name = tof.closest_direction
            msg = f"Stop! Obstacle {dir_name}, {int(round(tof.min_valid_cm))} centimeters"
            if self.voice.speak(
                msg,
                priority=AlertPriority.CRITICAL,
                dedupe_key=f"tof:{dir_name}",
                cooldown_sec=3.0,
            ):
                triggered.append(msg)

        # Prioritize approaching/near objects first, then newly tracked objects
        dets = sorted(
            det_res.get("detections", []),
            key=lambda d: (
                not d.get("approaching", False),
                d.get("proximity") != "near",
                not d.get("is_new_announcement", False),
            ),
        )
        for det in dets:
            should_speak = (
                det.get("approaching")
                or det.get("proximity") == "near"
                or det.get("is_new_announcement")
            )
            if not should_speak:
                continue
            dist_match = None
            if tof is not None and det.get("direction") == "ahead":
                dist_match = tof.front_cm
            elif tof is not None and det.get("direction") == "left":
                dist_match = tof.left_cm
            elif tof is not None and det.get("direction") == "right":
                dist_match = tof.right_cm

            if self.voice.announce_obstacle(
                object_name=det["object"],
                direction=det.get("direction", "ahead"),
                proximity=det.get("proximity", "mid"),
                approaching=bool(det.get("approaching", False)),
                distance_cm=dist_match,
            ):
                triggered.append(det["object"])
                break  # Speak one clearest hazard per cycle

        if det_res.get("low_light"):
            if self.voice.speak(
                "Warning, low light",
                priority=AlertPriority.NORMAL,
                dedupe_key="sys:low_light",
                cooldown_sec=20.0,
            ):
                triggered.append("low_light")

        return triggered

    def analyze_image(self, image: np.ndarray, large_board: bool = False) -> dict[str, Any]:
        """Run both Object Detection and OCR on a single image."""
        det_res = self.detector.detect_detailed(image, track=False)
        reader = self.get_ocr_reader()
        ocr_res = (
            reader.read_large_board(image, grid=(2, 2), preprocess_mode="clahe")
            if large_board
            else reader.read_text_detailed(image, preprocess_mode="auto")
        )
        return {
            "objects": det_res["objects"],
            "object_details": det_res,
            "ocr": {"text": ocr_res["text"], "confidence": ocr_res["confidence"]},
            "ocr_details": ocr_res,
        }


def draw_simple_hud(
    frame: np.ndarray,
    mode_name: str,
    fps: float,
    last_ocr: str = "",
    voice_on: bool = True,
    auto_ocr: bool = False,
    tof: Optional[DistanceReading] = None,
) -> np.ndarray:
    """Draw a minimal, fast 1-bar status overlay without hurting FPS."""
    canvas = frame.copy()
    h, w = canvas.shape[:2]
    cv2.rectangle(canvas, (0, 0), (w, 26), (20, 20, 20), -1)
    v_tag = "V:ON" if voice_on else "V:OFF"
    a_tag = " A:ON" if auto_ocr else ""
    d_tag = f" {int(round(tof.min_valid_cm))}cm" if (tof and tof.min_valid_cm) else ""
    text = f"{mode_name} | {fps:.1f}FPS | {v_tag}{a_tag}{d_tag} | [1]Cam [2]Det [Space]OCR [q]Quit"
    cv2.putText(canvas, text, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 255), 1)

    if last_ocr:
        cv2.rectangle(canvas, (0, h - 24), (w, h), (20, 20, 20), -1)
        cv2.putText(
            canvas,
            f"OCR: {last_ocr[:52]}",
            (8, h - 7),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (255, 255, 255),
            1,
        )
    return canvas


def _run_ocr_snapshot(
    app: SimpleSpectaclesApp,
    cam_stream: Optional[ESP32CameraStream],
    fallback_frame: np.ndarray,
    large_board: bool = False,
) -> str:
    snap = fallback_frame
    if cam_stream is not None:
        try:
            vga = cam_stream.capture_ocr_frame("vga")
            if vga is not None and vga.size > 0:
                snap = vga
        except Exception:
            pass

    reader = app.get_ocr_reader()
    res = (
        reader.read_large_board(snap, grid=(2, 2), preprocess_mode="clahe")
        if large_board
        else reader.read_text_detailed(snap, preprocess_mode="auto")
    )
    print("\n[OCR]", json.dumps({"text": res["text"], "confidence": res["confidence"]}, ensure_ascii=False))
    app.voice.announce_ocr(res["text"])

    out_dir = REPORTS_DIR / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    annotated = reader.draw_annotations(snap, res)
    cv2.imwrite(str(out_dir / "live_ocr_latest.png"), annotated)
    cv2.imshow("OCR Result", annotated)
    return res["text"] or "(no text)"


def run_pdf_viewer(app: SimpleSpectaclesApp, pdf_path: Path, dpi: int = 160) -> None:
    """Interactive PDF viewer: flip pages with N/P, read aloud with V, quit with Q."""
    try:
        import pymupdf as fitz
    except ImportError:
        import fitz

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    reader = app.get_ocr_reader()
    zoom = dpi / 72.0
    matrix = fitz.Matrix(zoom, zoom)

    with app.voice, fitz.open(str(pdf_path)) as doc:
        total_pages = len(doc)
        if total_pages == 0:
            print("PDF has 0 pages.")
            return

        page_idx = 0
        cache: dict[int, tuple[np.ndarray, dict[str, Any]]] = {}
        print(f"PDF loaded: {pdf_path.name} ({total_pages} pages)")
        print("Keys: [n] Next page  [p] Prev page  [v] Speak page  [q] Quit")

        while True:
            if page_idx not in cache:
                pix = doc[page_idx].get_pixmap(matrix=matrix, alpha=False)
                rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                res = reader.read_text_detailed(bgr, preprocess_mode="document")
                vis = reader.draw_annotations(bgr, res)
                h, w = vis.shape[:2]
                if max(h, w) > 950:
                    scale = 950.0 / max(h, w)
                    vis = cv2.resize(vis, (int(w * scale), int(h * scale)))
                cv2.putText(
                    vis,
                    f"Page {page_idx + 1}/{total_pages} | [n]Next [p]Prev [v]Read [q]Quit",
                    (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 255),
                    2,
                )
                cache[page_idx] = (vis, res)
                print(f"\n--- Page {page_idx + 1}/{total_pages} (conf={res['confidence']}) ---")
                print(res["text"] or "(no text)")
                app.voice.announce_ocr(res["text"])

            vis, res = cache[page_idx]
            cv2.imshow("SmartSpectacles - PDF Reader", vis)
            key = cv2.waitKey(50) & 0xFF
            if key == ord("q") or cv2.getWindowProperty("SmartSpectacles - PDF Reader", cv2.WND_PROP_VISIBLE) < 1:
                break
            elif key in (ord("n"), ord(" "), 83) and page_idx < total_pages - 1:
                page_idx += 1
            elif key in (ord("p"), 81) and page_idx > 0:
                page_idx -= 1
            elif key == ord("v"):
                app.voice.announce_ocr(res["text"])

    cv2.destroyAllWindows()


def run_live(app: SimpleSpectaclesApp, source: str, start_mode: int = 2) -> None:
    """Single-loop live viewer + detector + ToF + Voice + on-demand/auto OCR."""
    window_name = "SmartSpectacles"
    is_http = source.startswith("http://") or source.startswith("https://")
    mode = 1 if start_mode == 1 else 2

    if mode == 2:
        app.detector.load_model()

    print(f"Source: {source}")
    print("Keys: [1]Cam [2]Detect [Space]OCR [l]Large-Board [a]Auto-OCR [v]Voice [q]Quit")

    app.voice.start()
    if app.voice.enabled:
        app.voice.speak("Smart Spectacles ready", priority=AlertPriority.NORMAL, dedupe_key="sys:ready")
    cam_stream: Optional[ESP32CameraStream] = None
    cap: Optional[cv2.VideoCapture] = None
    if is_http:
        cam_stream = ESP32CameraStream(stream_url=source, connect_timeout=3.0).start()
    else:
        cap_src: Any = int(source) if source.isdigit() else source
        cap = cv2.VideoCapture(cap_src)
        if not cap.isOpened():
            app.voice.stop()
            raise ConnectionError(f"Unable to open camera source: {source}")

    last_id = 0
    latest_frame: Optional[np.ndarray] = None
    last_ocr_text = ""
    auto_ocr = False
    last_auto_ocr_ts = 0.0
    last_tof_poll = 0.0
    latest_tof: Optional[DistanceReading] = None
    fps_count = 0
    fps_t0 = time.monotonic()
    measured_fps = 0.0
    last_wait_draw = 0.0

    try:
        while True:
            now = time.monotonic()
            if app.tof_reader is not None and (now - last_tof_poll) >= 0.25:
                last_tof_poll = now
                latest_tof = app.tof_reader.read()

            frame: Optional[np.ndarray] = None
            if cam_stream is not None:
                ok, frm, last_id = cam_stream.read_new(last_id, timeout=0.04)
                if ok and frm is not None:
                    frame = frm
            elif cap is not None:
                ok, frm = cap.read()
                if not ok or frm is None:
                    break
                frame = frm

            if frame is not None:
                latest_frame = frame
                if mode == 2:
                    det_res = app.detector.detect_detailed(frame, track=True)
                    if det_res["new_announcements"]:
                        print("[DETECT]", json.dumps(det_res["new_announcements"]))
                    app.process_alerts(det_res, tof=latest_tof)
                    vis = app.detector.draw_detections(frame, det_res, fps_override=measured_fps)
                else:
                    vis = frame

                fps_count += 1
                elapsed = time.monotonic() - fps_t0
                if elapsed >= 1.0:
                    measured_fps = fps_count / elapsed
                    fps_count = 0
                    fps_t0 = time.monotonic()

                vis = draw_simple_hud(
                    vis,
                    MODE_NAMES[mode],
                    measured_fps,
                    last_ocr_text,
                    voice_on=app.voice.enabled,
                    auto_ocr=auto_ocr,
                    tof=latest_tof,
                )
                cv2.imshow(window_name, vis)

                if auto_ocr and (time.monotonic() - last_auto_ocr_ts) >= 4.0:
                    last_auto_ocr_ts = time.monotonic()
                    last_ocr_text = _run_ocr_snapshot(app, cam_stream, frame, large_board=False)
            elif latest_frame is None and (time.monotonic() - last_wait_draw) >= 0.25:
                last_wait_draw = time.monotonic()
                blank = np.zeros((240, 440, 3), dtype=np.uint8)
                err = cam_stream.last_error if cam_stream is not None else "connecting"
                cv2.putText(
                    blank,
                    f"Waiting for camera... ({err or 'connecting'})",
                    (10, 120),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (0, 180, 255),
                    1,
                )
                cv2.imshow(window_name, blank)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                break
            elif key == ord("1"):
                mode = 1
                print("Mode -> CAMERA")
            elif key == ord("2"):
                app.detector.load_model()
                mode = 2
                print("Mode -> DETECT")
            elif key == ord("v"):
                app.voice.enabled = not app.voice.enabled
                print(f"Voice -> {'ON' if app.voice.enabled else 'OFF'}")
                if app.voice.enabled:
                    app.voice.speak("Voice on", priority=AlertPriority.NORMAL, dedupe_key="sys:von", cooldown_sec=0.5)
            elif key == ord("a"):
                auto_ocr = not auto_ocr
                last_auto_ocr_ts = 0.0
                print(f"Auto-OCR -> {'ON' if auto_ocr else 'OFF'}")
            elif key in (ord(" "), ord("3")) and latest_frame is not None:
                busy = draw_simple_hud(latest_frame, "READING TEXT...", measured_fps, last_ocr_text)
                cv2.imshow(window_name, busy)
                cv2.waitKey(1)
                last_ocr_text = _run_ocr_snapshot(app, cam_stream, latest_frame, large_board=False)
            elif key == ord("l") and latest_frame is not None:
                busy = draw_simple_hud(latest_frame, "LARGE-BOARD OCR...", measured_fps, last_ocr_text)
                cv2.imshow(window_name, busy)
                cv2.waitKey(1)
                last_ocr_text = _run_ocr_snapshot(app, cam_stream, latest_frame, large_board=True)
    finally:
        app.voice.stop()
        if app.tof_reader is not None:
            app.tof_reader.close()
        if cam_stream is not None:
            cam_stream.stop()
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()


def _run_all_tests() -> int:
    cmd = [sys.executable, "-m", "pytest", str(PROJECT_ROOT / "tests"), "-v"]
    return subprocess.call(cmd)


def resolve_esp32_stream_url(
    candidates: tuple[str, ...] = (
        DEFAULT_STREAM_URL,
        "http://spectacles.local:81/stream",
        "http://192.168.4.1:81/stream",
    ),
    timeout_sec: float = 0.8,
) -> str:
    """Auto-detect a reachable ESP32-CAM stream URL without asking the user to type."""
    seen: set[str] = set()
    for stream_url in candidates:
        if not stream_url or stream_url in seen:
            continue
        seen.add(stream_url)
        parsed = urlparse(stream_url)
        status_url = f"{parsed.scheme or 'http'}://{parsed.hostname}/status"
        try:
            with urlopen(status_url, timeout=timeout_sec) as resp:
                if resp.status == 200:
                    print(f"[AUTO-CONNECT] Found ESP32 at {stream_url}")
                    return stream_url
        except Exception:
            continue
    return candidates[0]


def integrated_argv(args: argparse.Namespace) -> list[str]:
    """Translate this launcher's flags into integration.main arguments."""
    camera = "0" if args.webcam else args.source
    sensor = args.tof_port or args.tof_url or "none"
    argv = ["--camera", camera, "--sensor", sensor, "--detector", "auto",
            "--conf", str(args.conf), "--imgsz", str(args.imgsz),
            "--languages", *[x.strip() for x in args.lang.split(",") if x.strip()]]
    if args.cam_only:
        argv += ["--mode", "camera"]
    no_ai = getattr(args, "no_ai", False)
    argv += ["--hazards", "none" if no_ai else getattr(args, "hazards", "auto"),
             "--depth", "none" if no_ai else getattr(args, "depth", "auto")]
    if args.no_voice:
        argv.append("--no-voice")
    if args.duration is not None:
        argv += ["--duration", str(args.duration)]
    return argv


def run_integrated(args: argparse.Namespace) -> int:
    from integration.main import main as integrated_main

    return integrated_main(integrated_argv(args))


def main() -> None:
    parser = argparse.ArgumentParser(description="AI Smart Spectacles — Simple Integration App")
    parser.add_argument("--source", default="auto", help="ESP32 stream URL, 'auto', or webcam index")
    parser.add_argument("--webcam", action="store_true", help="Use laptop webcam instead of ESP32")
    parser.add_argument("--image", type=Path, default=None, help="Run Detect + OCR on one image")
    parser.add_argument("--pdf", type=Path, default=None, help="Open interactive PDF reader (or --no-view for JSON)")
    parser.add_argument("--no-view", action="store_true", help="Print PDF JSON without GUI window")
    parser.add_argument("--test", action="store_true", help="Run all unit tests")
    parser.add_argument("--cam-only", action="store_true", help="Start in Camera-only mode")
    parser.add_argument("--no-voice", action="store_true", help="Mute spoken voice alerts")
    parser.add_argument("--tof-port", default=None, help="Optional ESP32 USB Serial port (e.g. COM5)")
    parser.add_argument("--tof-url", default=None, help="Optional ESP32 Wi-Fi distance URL")
    parser.add_argument("--lang", default="en", help="OCR languages (e.g. en or kn,en)")
    parser.add_argument("--conf", type=float, default=0.35, help="YOLO confidence threshold")
    parser.add_argument("--imgsz", type=int, default=320, help="YOLO input size (default 320)")
    parser.add_argument("--simple", action="store_true", help="Use the earlier single-loop live viewer")
    parser.add_argument("--hazards", default="auto", help="Hazard AI (stairs, potholes...): auto, none or weights path")
    parser.add_argument("--depth", default="auto", help="AI distance estimation: auto, none or model id")
    parser.add_argument("--no-ai", action="store_true", help="Disable the hazard and depth AI add-ons")
    parser.add_argument("--duration", type=float, default=None, help="Live mode: stop after N seconds")
    args = parser.parse_args()

    if args.test:
        sys.exit(_run_all_tests())

    if args.pdf is None and args.image is None and not args.simple:
        sys.exit(run_integrated(args))

    tof_reader = (
        ToFSensorReader(serial_port=args.tof_port, http_url=args.tof_url)
        if (args.tof_port or args.tof_url)
        else None
    )
    langs = tuple(item.strip() for item in args.lang.split(",") if item.strip())
    app = SimpleSpectaclesApp(
        languages=langs,
        conf_threshold=args.conf,
        imgsz=args.imgsz,
        voice_enabled=not args.no_voice,
        tof_reader=tof_reader,
    )

    if args.pdf is not None:
        if args.no_view:
            print(json.dumps(app.get_ocr_reader().read_pdf(args.pdf), indent=2, ensure_ascii=False))
        else:
            run_pdf_viewer(app, args.pdf)
        return

    if args.image is not None:
        img = cv2.imread(str(args.image))
        if img is None:
            raise FileNotFoundError(f"Could not read image: {args.image}")
        out = app.analyze_image(img)
        print("Objects:", json.dumps(out["objects"], indent=2))
        print("OCR:", json.dumps(out["ocr"], indent=2, ensure_ascii=False))
        with app.voice:
            app.process_alerts(out["object_details"])
            if out["ocr"]["text"]:
                app.voice.announce_ocr(out["ocr"]["text"])
            time.sleep(0.2)
        cv2.imshow("Objects", app.detector.draw_detections(img, out["object_details"]))
        cv2.imshow("OCR", app.get_ocr_reader().draw_annotations(img, out["ocr_details"]))
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        return

    if args.webcam:
        source = "0"
    elif args.source == "auto":
        source = resolve_esp32_stream_url()
    else:
        source = args.source
    run_live(app, source=source, start_mode=1 if args.cam_only else 2)


if __name__ == "__main__":
    main()
