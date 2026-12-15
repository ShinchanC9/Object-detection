"""Member 2 — Computer Vision, YOLOv8n Object Detection & ByteTrack Tracking.

Optimized for ESP32-CAM (GC2145) HTTP MJPEG streams and real-time Smart Spectacles use:
1. Non-blocking background stream + inference pipeline (zero frame backlog).
2. Fast adaptive low-light / low-contrast enhancement for GC2145 frames (<2 ms on QVGA).
3. Pretrained YOLOv8n detection + ByteTrack tracking with box-flicker smoothing.
4. Proximity tagging (near / mid / far) and repeated-announcement suppression for TTS.
5. Section 6 JSON output: [{"object": "person", "confidence": 0.91, "track_id": 1}, ...]
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import threading
import time
from typing import Any, Optional, Sequence, Union

import cv2
import numpy as np
import torch
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from camera.stream import DEFAULT_STREAM_URL, ESP32CameraStream  # noqa: E402

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "models" / "yolov8n.pt"
DEFAULT_TRACKER_PATH = Path(__file__).resolve().parent / "bytetrack_esp32.yaml"
DEFAULT_REPORTS_DIR = Path(__file__).resolve().parent / "reports"

# COCO class IDs most relevant to indoor/outdoor navigation for visually impaired users
NAVIGATION_COCO_CLASSES: tuple[int, ...] = (
    0,   # person
    1,   # bicycle
    2,   # car
    3,   # motorcycle
    5,   # bus
    7,   # truck
    9,   # traffic light
    11,  # stop sign
    13,  # bench
    15,  # cat
    16,  # dog
    24,  # backpack
    26,  # handbag
    28,  # suitcase
    39,  # bottle
    41,  # cup
    56,  # chair
    57,  # couch
    58,  # potted plant
    59,  # bed
    60,  # dining table
    62,  # tv
    63,  # laptop
    67,  # cell phone
    73,  # book
)


@dataclass(frozen=True)
class TrackedObject:
    """Single tracked detection with bounding box, confidence, proximity, and ByteTrack ID."""

    object_name: str
    confidence: float
    track_id: Optional[int]
    bbox: list[int]
    proximity: str = "mid"
    direction: str = "ahead"
    approaching: bool = False
    is_new_announcement: bool = False

    def to_contract_dict(self) -> dict[str, Any]:
        """Return Section 6 integration format: {"object", "confidence", "track_id"}."""
        return {
            "object": self.object_name,
            "confidence": round(self.confidence, 2),
            "track_id": self.track_id,
        }

    def to_detailed_dict(self) -> dict[str, Any]:
        return {
            "object": self.object_name,
            "confidence": round(self.confidence, 4),
            "track_id": self.track_id,
            "bbox": self.bbox,
            "proximity": self.proximity,
            "direction": self.direction,
            "approaching": self.approaching,
            "is_new_announcement": self.is_new_announcement,
        }


class TrackAnnouncementFilter:
    """Suppress repeated voice announcements for already-tracked objects."""

    def __init__(self, cooldown_sec: float = 8.0, expire_sec: float = 15.0) -> None:
        self.cooldown_sec = float(cooldown_sec)
        self.expire_sec = float(expire_sec)
        self._seen_tracks: dict[int, tuple[str, float, float]] = {}

    def filter_new(
        self,
        detections: Sequence[TrackedObject],
        now: Optional[float] = None,
    ) -> list[TrackedObject]:
        """Return detections that should be announced now and mark them as announced."""
        ts = time.monotonic() if now is None else float(now)

        expired = [
            tid for tid, (_, _, last_seen) in self._seen_tracks.items()
            if (ts - last_seen) > self.expire_sec
        ]
        for tid in expired:
            del self._seen_tracks[tid]

        to_announce: list[TrackedObject] = []
        for det in detections:
            if det.track_id is None:
                continue
            prev = self._seen_tracks.get(det.track_id)
            if prev is None:
                self._seen_tracks[det.track_id] = (det.object_name, ts, ts)
                to_announce.append(det)
            else:
                prev_name, last_announced, _ = prev
                should_reannounce = (
                    prev_name != det.object_name
                    or (ts - last_announced) >= self.cooldown_sec
                )
                if should_reannounce:
                    self._seen_tracks[det.track_id] = (det.object_name, ts, ts)
                    to_announce.append(det)
                else:
                    self._seen_tracks[det.track_id] = (prev_name, last_announced, ts)
        return to_announce

    def reset(self) -> None:
        self._seen_tracks.clear()


class BoxStabilizer:
    """EMA-smooth tracked bounding boxes and hold brief 1-2 frame dropouts on blurry streams."""

    def __init__(self, alpha: float = 0.65, hold_frames: int = 2) -> None:
        self.alpha = float(alpha)
        self.hold_frames = int(hold_frames)
        # track_id -> (smoothed_bbox, last_obj, missed_frames)
        self._tracks: dict[int, tuple[list[float], TrackedObject, int]] = {}

    def update(self, detections: Sequence[TrackedObject]) -> list[TrackedObject]:
        active_ids: set[int] = set()
        stabilized: list[TrackedObject] = []

        for det in detections:
            if det.track_id is None:
                stabilized.append(det)
                continue

            tid = det.track_id
            active_ids.add(tid)
            prev = self._tracks.get(tid)
            if prev is None:
                smooth = [float(v) for v in det.bbox]
            else:
                old_box = prev[0]
                a = self.alpha
                smooth = [a * float(c) + (1.0 - a) * o for c, o in zip(det.bbox, old_box)]

            rounded = [int(round(v)) for v in smooth]
            updated = TrackedObject(
                object_name=det.object_name,
                confidence=det.confidence,
                track_id=tid,
                bbox=rounded,
                proximity=det.proximity,
                direction=det.direction,
                approaching=det.approaching,
                is_new_announcement=det.is_new_announcement,
            )
            self._tracks[tid] = (smooth, updated, 0)
            stabilized.append(updated)

        # Hold recently tracked boxes briefly to eliminate 1-2 frame blur flicker
        to_delete: list[int] = []
        for tid, (smooth, last_obj, missed) in list(self._tracks.items()):
            if tid in active_ids:
                continue
            next_missed = missed + 1
            if next_missed <= self.hold_frames:
                self._tracks[tid] = (smooth, last_obj, next_missed)
                stabilized.append(
                    TrackedObject(
                        object_name=last_obj.object_name,
                        confidence=last_obj.confidence,
                        track_id=last_obj.track_id,
                        bbox=last_obj.bbox,
                        proximity=last_obj.proximity,
                        direction=last_obj.direction,
                        approaching=False,
                        is_new_announcement=False,
                    )
                )
            else:
                to_delete.append(tid)

        for tid in to_delete:
            del self._tracks[tid]

        return stabilized

    def reset(self) -> None:
        self._tracks.clear()


class ObjectDetector:
    """YOLOv8n + ByteTrack detector & tracker optimized for ESP32-CAM streams."""

    _SHARPEN_KERNEL = np.array(
        [[0.0, -0.25, 0.0], [-0.25, 2.0, -0.25], [0.0, -0.25, 0.0]],
        dtype=np.float32,
    )

    def __init__(
        self,
        model_path: Union[str, Path] = DEFAULT_MODEL_PATH,
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.45,
        imgsz: int = 416,
        max_det: int = 20,
        agnostic_nms: bool = True,
        tracker: Optional[str] = None,
        device: Optional[str] = None,
        auto_enhance: bool = True,
        stabilize_boxes: bool = True,
        announcement_cooldown_sec: float = 8.0,
    ) -> None:
        self.model_path = Path(model_path)
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self.imgsz = int(imgsz)
        self.max_det = int(max_det)
        self.agnostic_nms = bool(agnostic_nms)
        if tracker is not None:
            self.tracker = tracker
        elif DEFAULT_TRACKER_PATH.exists():
            self.tracker = str(DEFAULT_TRACKER_PATH)
        else:
            self.tracker = "bytetrack.yaml"
        self.device = device or ("0" if torch.cuda.is_available() else "cpu")
        self.use_half = self.device != "cpu"
        self.auto_enhance = bool(auto_enhance)
        self.stabilize_boxes = bool(stabilize_boxes)
        self._model: Optional[YOLO] = None
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self._area_baseline: dict[int, float] = {}
        self.box_stabilizer = BoxStabilizer(alpha=0.65, hold_frames=2)
        self.announcement_filter = TrackAnnouncementFilter(
            cooldown_sec=announcement_cooldown_sec
        )

    def load_model(self) -> YOLO:
        """Load and warm up the pretrained YOLOv8n model."""
        if self._model is None:
            self.model_path.parent.mkdir(parents=True, exist_ok=True)
            self._model = YOLO(str(self.model_path))
        return self._model

    @staticmethod
    def preprocess_frame(
        frame: np.ndarray,
        max_dim: Optional[int] = None,
    ) -> np.ndarray:
        """Validate and optionally resize a BGR frame while preserving aspect ratio."""
        if frame is None or frame.size == 0:
            raise ValueError("Input frame is empty.")
        if max_dim is None or max_dim <= 0:
            return frame
        h, w = frame.shape[:2]
        largest = max(h, w)
        if largest <= max_dim:
            return frame
        scale = max_dim / float(largest)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)

    def enhance_frame(self, frame: np.ndarray, force: bool = False) -> tuple[np.ndarray, bool]:
        """Boost dim/soft GC2145 frames via fast L-channel CLAHE and mild edge sharpening.

        Returns (processed_bgr, was_enhanced). Only runs the needed step(s) unless
        `force=True` to keep CPU latency minimal on well-lit, sharp frames.
        """
        if frame is None or frame.size == 0:
            raise ValueError("Input frame is empty.")

        sample = frame[::4, ::4, 1]
        mean_val = float(np.mean(sample))
        std_val = float(np.std(sample))
        blur_var = float(cv2.Laplacian(sample, cv2.CV_32F).var())

        need_tone = force or not (85.0 <= mean_val <= 185.0 and std_val >= 32.0)
        need_sharpen = force or (blur_var < 120.0)
        if not need_tone and not need_sharpen:
            return frame, False

        out = frame
        if need_tone:
            ycrcb = cv2.cvtColor(out, cv2.COLOR_BGR2YCrCb)
            y_chan, cr_chan, cb_chan = cv2.split(ycrcb)
            y_enhanced = self._clahe.apply(y_chan)
            out = cv2.cvtColor(cv2.merge((y_enhanced, cr_chan, cb_chan)), cv2.COLOR_YCrCb2BGR)
        if need_sharpen:
            out = cv2.filter2D(out, -1, self._SHARPEN_KERNEL)
        return out, True

    @staticmethod
    def _estimate_proximity(bbox: Sequence[int], frame_w: int, frame_h: int) -> str:
        """Classify rough proximity from bounding box coverage area."""
        area_frame = max(1.0, float(frame_w * frame_h))
        bw = max(0, bbox[2] - bbox[0])
        bh = max(0, bbox[3] - bbox[1])
        ratio = (bw * bh) / area_frame
        if ratio >= 0.22:
            return "near"
        if ratio >= 0.05:
            return "mid"
        return "far"

    @staticmethod
    def _estimate_direction(bbox: Sequence[int], frame_w: int) -> str:
        """Estimate horizontal direction (left / ahead / right) from box center."""
        cx = 0.5 * (bbox[0] + bbox[2])
        norm_x = cx / max(1.0, float(frame_w))
        if norm_x < 0.33:
            return "left"
        if norm_x > 0.67:
            return "right"
        return "ahead"

    def _update_approaching(
        self,
        track_id: Optional[int],
        bbox: Sequence[int],
        frame_w: int,
        frame_h: int,
    ) -> bool:
        """Detect whether a tracked object is growing significantly larger (approaching)."""
        if track_id is None:
            return False
        area = float(max(0, bbox[2] - bbox[0]) * max(0, bbox[3] - bbox[1]))
        frame_area = max(1.0, float(frame_w * frame_h))
        baseline = self._area_baseline.get(track_id)
        if baseline is None:
            self._area_baseline[track_id] = area
            return False
        approaching = (area / frame_area) >= 0.03 and area >= (baseline * 1.22)
        self._area_baseline[track_id] = 0.85 * baseline + 0.15 * area
        return approaching

    def detect_detailed(
        self,
        frame: np.ndarray,
        track: bool = True,
        classes: Optional[Sequence[int]] = None,
        imgsz: Optional[int] = None,
        enhance: Optional[bool] = None,
    ) -> dict[str, Any]:
        """Run YOLOv8n (+ ByteTrack if track=True) and return rich diagnostics + contract items."""
        t0 = time.perf_counter()
        prepared = self.preprocess_frame(frame)
        mean_luma = float(np.mean(prepared[::4, ::4, 1]))
        low_light = mean_luma < 40.0

        do_enhance = self.auto_enhance if enhance is None else bool(enhance)
        was_enhanced = False
        if do_enhance:
            prepared, was_enhanced = self.enhance_frame(prepared)

        model = self.load_model()
        infer_size = self.imgsz if imgsz is None else int(imgsz)

        common_kwargs: dict[str, Any] = {
            "conf": self.conf_threshold,
            "iou": self.iou_threshold,
            "imgsz": infer_size,
            "max_det": self.max_det,
            "agnostic_nms": self.agnostic_nms,
            "device": self.device,
            "verbose": False,
        }
        if self.use_half:
            common_kwargs["half"] = True
        if classes is not None:
            common_kwargs["classes"] = list(classes)

        if track:
            results = model.track(
                prepared,
                persist=True,
                tracker=self.tracker,
                **common_kwargs,
            )
        else:
            results = model.predict(prepared, **common_kwargs)

        h, w = prepared.shape[:2]
        raw_objects: list[TrackedObject] = []
        if results and results[0].boxes is not None:
            boxes = results[0].boxes
            names = results[0].names or model.names
            xyxy_list = boxes.xyxy.cpu().tolist()
            cls_list = boxes.cls.cpu().tolist()
            conf_list = boxes.conf.cpu().tolist()
            id_list = (
                boxes.id.int().cpu().tolist()
                if boxes.id is not None
                else [None] * len(xyxy_list)
            )

            for xyxy, cls_idx, conf, tid in zip(xyxy_list, cls_list, conf_list, id_list):
                label = str(names.get(int(cls_idx), int(cls_idx)))
                bbox = [int(round(v)) for v in xyxy]
                track_int = int(tid) if tid is not None else None
                raw_objects.append(
                    TrackedObject(
                        object_name=label,
                        confidence=float(conf),
                        track_id=track_int,
                        bbox=bbox,
                        proximity=self._estimate_proximity(bbox, w, h),
                        direction=self._estimate_direction(bbox, w),
                        approaching=self._update_approaching(track_int, bbox, w, h) if track else False,
                    )
                )

        new_items = self.announcement_filter.filter_new(raw_objects) if track else []
        new_ids = {item.track_id for item in new_items if item.track_id is not None}

        final_objects = [
            TrackedObject(
                object_name=obj.object_name,
                confidence=obj.confidence,
                track_id=obj.track_id,
                bbox=obj.bbox,
                proximity=obj.proximity,
                direction=obj.direction,
                approaching=obj.approaching,
                is_new_announcement=(obj.track_id in new_ids),
            )
            for obj in raw_objects
        ]
        if track and self.stabilize_boxes:
            final_objects = self.box_stabilizer.update(final_objects)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        inst_fps = round(1000.0 / max(latency_ms, 1e-3), 2)

        return {
            "objects": [obj.to_contract_dict() for obj in final_objects],
            "new_announcements": [obj.to_contract_dict() for obj in new_items],
            "detections": [obj.to_detailed_dict() for obj in final_objects],
            "latency_ms": latency_ms,
            "fps": inst_fps,
            "device": "cuda" if self.device != "cpu" else "cpu",
            "imgsz": infer_size,
            "enhanced": was_enhanced,
            "low_light": low_light,
        }

    def detect(
        self,
        frame: np.ndarray,
        track: bool = True,
        classes: Optional[Sequence[int]] = None,
    ) -> list[dict[str, Any]]:
        """Return Section 6 output: [{"object": str, "confidence": float, "track_id": int|None}]."""
        return self.detect_detailed(frame, track=track, classes=classes)["objects"]

    @staticmethod
    def draw_detections(
        frame: np.ndarray,
        detailed_result: dict[str, Any],
        fps_override: Optional[float] = None,
        extra_tag: str = "",
    ) -> np.ndarray:
        """Render bounding boxes, class names, confidence scores, proximity, track IDs, and FPS."""
        canvas = frame.copy()
        for det in detailed_result.get("detections", []):
            x1, y1, x2, y2 = det["bbox"]
            tid = det.get("track_id")
            prox = det.get("proximity", "mid")
            direction = det.get("direction", "ahead")
            approaching = det.get("approaching", False)
            is_new = det.get("is_new_announcement", False)
            if prox == "near" or approaching:
                color = (0, 80, 255)
            elif is_new:
                color = (0, 255, 255)
            else:
                color = (0, 220, 0)

            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
            id_tag = f"#{tid} " if tid is not None else ""
            app_tag = " !" if approaching else ""
            label = f"{id_tag}{det['object']} {det['confidence']:.2f} [{prox}/{direction}{app_tag}]"
            cv2.putText(
                canvas,
                label,
                (x1, max(18, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.46,
                color,
                2,
                cv2.LINE_AA,
            )

        fps_val = fps_override if fps_override is not None else detailed_result.get("fps", 0.0)
        enh_tag = " CLAHE" if detailed_result.get("enhanced") else ""
        header = (
            f"{fps_val:.1f} FPS | {detailed_result.get('latency_ms', 0):.0f}ms | "
            f"sz={detailed_result.get('imgsz', 320)}{enh_tag}{extra_tag}"
        )
        cv2.putText(canvas, header, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 0), 2)
        return canvas


_DEFAULT_DETECTOR: Optional[ObjectDetector] = None


def detect_objects(
    frame: np.ndarray,
    conf_threshold: float = 0.35,
    imgsz: int = 320,
    track: bool = True,
) -> list[dict[str, Any]]:
    """Convenience integration function for Member 4 (`integration/main.py`)."""
    global _DEFAULT_DETECTOR
    if (
        _DEFAULT_DETECTOR is None
        or _DEFAULT_DETECTOR.conf_threshold != conf_threshold
        or _DEFAULT_DETECTOR.imgsz != imgsz
    ):
        _DEFAULT_DETECTOR = ObjectDetector(conf_threshold=conf_threshold, imgsz=imgsz)
    return _DEFAULT_DETECTOR.detect(frame, track=track)


def benchmark_detector(
    frames: Sequence[np.ndarray],
    imgsz_options: Sequence[int] = (256, 320, 416, 640),
    report_path: Optional[Path] = DEFAULT_REPORTS_DIR / "detection_performance_report.md",
) -> list[dict[str, Any]]:
    """Measure steady-state FPS and latency across input sizes and write Deliverable 6 report."""
    if not frames:
        raise ValueError("Provide at least one frame for benchmarking.")

    detector = ObjectDetector()
    detector.load_model()

    rows: list[dict[str, Any]] = []
    for size in imgsz_options:
        detector.announcement_filter.reset()
        detector.box_stabilizer.reset()
        # Warm up every resolution so JIT/allocator overhead isn't charged to the first bucket
        detector.detect_detailed(frames[0], track=True, imgsz=size)

        latencies: list[float] = []
        total_dets = 0
        t0 = time.perf_counter()
        for frame in frames:
            res = detector.detect_detailed(frame, track=True, imgsz=size)
            latencies.append(res["latency_ms"])
            total_dets += len(res["objects"])
        elapsed = max(time.perf_counter() - t0, 1e-6)
        avg_lat = round(sum(latencies) / len(latencies), 2)
        fps = round(len(frames) / elapsed, 2)
        rows.append(
            {
                "imgsz": size,
                "device": "cuda" if detector.device != "cpu" else "cpu",
                "frames": len(frames),
                "fps": fps,
                "avg_latency_ms": avg_lat,
                "avg_detections": round(total_dets / len(frames), 2),
            }
        )

    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            "# Object Detection & Tracking Performance Report (Member 2)",
            "",
            f"- **Model**: `{detector.model_path.name}` (YOLOv8n + ByteTrack)",
            f"- **Execution Device**: `{'cuda' if detector.device != 'cpu' else 'cpu'}`",
            f"- **Confidence Threshold**: `{detector.conf_threshold}`",
            f"- **Max Detections**: `{detector.max_det}`",
            f"- **Benchmark Frames**: `{len(frames)}`",
            "",
            "| Input Size (`imgsz`) | Device | Measured FPS | Avg Latency (ms) | Avg Detections |",
            "|---:|---|---:|---:|---:|",
        ]
        for row in rows:
            lines.append(
                f"| {row['imgsz']} | `{row['device']}` | {row['fps']} | "
                f"{row['avg_latency_ms']} | {row['avg_detections']} |"
            )
        report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return rows


def _run_esp32_async(
    stream_url: str,
    detector: ObjectDetector,
    cam_res: Optional[str] = None,
    priority_only: bool = False,
    no_track: bool = False,
) -> None:
    """Run non-blocking ESP32-CAM streaming + asynchronous YOLOv8+ByteTrack worker."""
    window_name = "SmartSpectacles - ESP32 YOLOv8 + ByteTrack"
    print(f"Connecting to ESP32 stream: {stream_url}")
    print(
        "Keys: [1] imgsz=256  [2] imgsz=320  [3] imgsz=416  "
        "[e] Enhance  [p] Priority Classes  [t] Track  [r] Reset IDs  [q] Quit"
    )

    state_lock = threading.Lock()
    stop_event = threading.Event()
    shared: dict[str, Any] = {
        "latest_result": None,
        "infer_fps": 0.0,
        "track_mode": not no_track,
        "priority_only": priority_only,
        "imgsz": detector.imgsz,
        "enhance": detector.auto_enhance,
    }

    with ESP32CameraStream(stream_url=stream_url, connect_timeout=3.0) as cam:
        try:
            status = cam.get_status()
            print(
                f"ESP32 reachable: sensor={status.get('sensor')} "
                f"psram={status.get('psram')} framesize={status.get('framesize')}"
            )
            if cam_res:
                print(f"Setting ESP32 framesize -> {cam_res.upper()} : {cam.set_framesize(cam_res)}")
        except Exception as exc:
            print(f"[WARNING] Cannot reach {cam.base_url}/status ({exc}).")
            print("Check that your laptop and ESP32 are on the same Wi-Fi and the IP matches.")

        def _inference_worker() -> None:
            last_id = 0
            count = 0
            fps_t0 = time.monotonic()
            while not stop_event.is_set():
                ok, frame, last_id = cam.read_new(last_id, timeout=0.1)
                if not ok or frame is None:
                    continue

                with state_lock:
                    t_mode = shared["track_mode"]
                    p_only = shared["priority_only"]
                    cur_sz = shared["imgsz"]
                    enh = shared["enhance"]

                cls_filter = NAVIGATION_COCO_CLASSES if p_only else None
                res = detector.detect_detailed(
                    frame,
                    track=t_mode,
                    classes=cls_filter,
                    imgsz=cur_sz,
                    enhance=enh,
                )
                if res["new_announcements"]:
                    print("[ANNOUNCE]", json.dumps(res["new_announcements"]))

                count += 1
                elapsed = time.monotonic() - fps_t0
                if elapsed >= 1.0:
                    with state_lock:
                        shared["infer_fps"] = count / elapsed
                    count = 0
                    fps_t0 = time.monotonic()

                with state_lock:
                    shared["latest_result"] = res

        worker = threading.Thread(target=_inference_worker, daemon=True)
        worker.start()

        try:
            latest_frame: Optional[np.ndarray] = None
            last_disp_id = 0
            while True:
                ok, frame, last_disp_id = cam.read_new(last_disp_id, timeout=0.03)
                if ok and frame is not None:
                    latest_frame = frame

                if latest_frame is not None and cam.is_connected:
                    with state_lock:
                        res = shared["latest_result"]
                        ifps = shared["infer_fps"]
                        p_only = shared["priority_only"]
                    extra = " | NAV" if p_only else " | ALL"
                    if res is not None:
                        vis = detector.draw_detections(
                            latest_frame,
                            res,
                            fps_override=ifps or res["fps"],
                            extra_tag=extra,
                        )
                    else:
                        vis = latest_frame.copy()
                        cv2.putText(
                            vis,
                            "Warming up YOLOv8n...",
                            (10, 24),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.55,
                            (0, 255, 255),
                            2,
                        )
                    cv2.imshow(window_name, vis)
                else:
                    blank = np.zeros((240, 460, 3), dtype=np.uint8)
                    cv2.putText(
                        blank,
                        f"Waiting for ESP32... ({cam.last_error or 'connecting'})",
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
                elif key == ord("1"):
                    with state_lock:
                        shared["imgsz"] = 256
                    print("Inference size -> 256")
                elif key == ord("2"):
                    with state_lock:
                        shared["imgsz"] = 320
                    print("Inference size -> 320")
                elif key == ord("3"):
                    with state_lock:
                        shared["imgsz"] = 416
                    print("Inference size -> 416")
                elif key == ord("e"):
                    with state_lock:
                        shared["enhance"] = not shared["enhance"]
                        val = shared["enhance"]
                    print(f"Auto low-light enhance -> {val}")
                elif key == ord("p"):
                    with state_lock:
                        shared["priority_only"] = not shared["priority_only"]
                        val = shared["priority_only"]
                    print(f"Navigation-priority classes only -> {val}")
                elif key == ord("t"):
                    with state_lock:
                        shared["track_mode"] = not shared["track_mode"]
                        val = shared["track_mode"]
                    print(f"ByteTrack tracking -> {val}")
                elif key == ord("r"):
                    detector.announcement_filter.reset()
                    detector.box_stabilizer.reset()
                    print("Announcement memory and box stabilizer reset.")
        finally:
            stop_event.set()
            worker.join(timeout=2.0)
            cv2.destroyAllWindows()


def _run_source(
    source: str,
    detector: ObjectDetector,
    cam_res: Optional[str] = None,
    priority_only: bool = False,
    skip_frames: int = 0,
    no_track: bool = False,
) -> None:
    """Run live detection on an ESP32 URL, webcam index, video file, or single image."""
    if source.startswith("http://") or source.startswith("https://"):
        _run_esp32_async(
            source,
            detector,
            cam_res=cam_res,
            priority_only=priority_only,
            no_track=no_track,
        )
        return

    src_path = Path(source)
    cls_filter = NAVIGATION_COCO_CLASSES if priority_only else None
    if src_path.exists() and src_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
        img = cv2.imread(str(src_path))
        if img is None:
            raise FileNotFoundError(f"Failed to read image: {src_path}")
        res = detector.detect_detailed(img, track=False, classes=cls_filter)
        print(json.dumps(res["objects"], indent=2))
        print(
            f"Latency: {res['latency_ms']} ms | FPS eq: {res['fps']} | "
            f"Device: {res['device']} | Enhanced: {res['enhanced']}"
        )
        vis = detector.draw_detections(img, res)
        cv2.imshow("SmartSpectacles - Object Detection", vis)
        print("Press any key in the window to close...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        return

    window_name = "SmartSpectacles - YOLOv8 + ByteTrack"
    track_mode = not no_track
    cap_source: Union[int, str] = int(source) if source.isdigit() else source
    cap = cv2.VideoCapture(cap_source)
    if not cap.isOpened():
        raise ConnectionError(f"Unable to open video source: {source}")

    try:
        frame_idx = 0
        fps_counter = 0
        fps_start = time.monotonic()
        measured_fps = 0.0
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            frame_idx += 1
            if skip_frames > 0 and (frame_idx % (skip_frames + 1)) != 0:
                continue

            res = detector.detect_detailed(frame, track=track_mode, classes=cls_filter)
            fps_counter += 1
            elapsed = time.monotonic() - fps_start
            if elapsed >= 1.0:
                measured_fps = fps_counter / elapsed
                fps_counter = 0
                fps_start = time.monotonic()

            if res["new_announcements"]:
                print("[ANNOUNCE]", json.dumps(res["new_announcements"]))

            vis = detector.draw_detections(frame, res, fps_override=measured_fps)
            cv2.imshow(window_name, vis)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def train_custom_model(
    data_yaml: Union[str, Path],
    base_model: Union[str, Path] = DEFAULT_MODEL_PATH,
    epochs: int = 50,
    imgsz: int = 416,
    batch: int = 16,
    project: Union[str, Path] = Path(__file__).resolve().parent / "runs",
    name: str = "smart_spectacles_custom",
) -> Path:
    """Fine-tune YOLOv8n on custom dataset (e.g. doors, stairs, signs) and return best.pt path."""
    yaml_path = Path(data_yaml)
    if not yaml_path.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {yaml_path}")

    device = "0" if torch.cuda.is_available() else "cpu"
    model = YOLO(str(base_model))
    results = model.train(
        data=str(yaml_path),
        epochs=int(epochs),
        imgsz=int(imgsz),
        batch=int(batch),
        device=device,
        project=str(project),
        name=name,
        exist_ok=True,
    )
    save_dir = Path(getattr(results, "save_dir", Path(project) / name))
    return save_dir / "weights" / "best.pt"


def main() -> None:
    parser = argparse.ArgumentParser(description="SmartSpectacles Member 2: YOLOv8 + ByteTrack")
    parser.add_argument(
        "--source",
        default=DEFAULT_STREAM_URL,
        help="ESP32 stream URL, webcam index (0), video file, or image path",
    )
    parser.add_argument(
        "--model",
        default=str(DEFAULT_MODEL_PATH),
        help="Path to YOLOv8 weights (e.g. detection/models/yolov8n.pt or custom best.pt)",
    )
    parser.add_argument("--conf", type=float, default=0.35, help="Confidence threshold (default 0.35)")
    parser.add_argument("--imgsz", type=int, default=416, help="YOLO inference size (256, 320, 416, 640)")
    parser.add_argument("--cam-res", default=None, help="Optional ESP32 framesize (qvga, cif, hvga, vga)")
    parser.add_argument("--priority-only", action="store_true", help="Only detect navigation-priority classes")
    parser.add_argument("--no-enhance", action="store_true", help="Disable auto low-light CLAHE boost")
    parser.add_argument("--skip", type=int, default=0, help="Frames to skip (local video/webcam)")
    parser.add_argument("--no-track", action="store_true", help="Disable ByteTrack tracking")
    parser.add_argument("--benchmark", action="store_true", help="Run FPS benchmark and save report")
    parser.add_argument("--train-data", type=Path, default=None, help="Fine-tune YOLOv8n on custom data.yaml")
    parser.add_argument("--epochs", type=int, default=50, help="Epochs for --train-data")
    args = parser.parse_args()

    if args.train_data is not None:
        best_weights = train_custom_model(
            data_yaml=args.train_data,
            base_model=args.model,
            epochs=args.epochs,
            imgsz=args.imgsz,
        )
        print(f"Fine-tuned weights saved to: {best_weights}")
        return

    detector = ObjectDetector(
        model_path=args.model,
        conf_threshold=args.conf,
        imgsz=args.imgsz,
        auto_enhance=not args.no_enhance,
    )
    detector.load_model()

    if args.benchmark:
        sample_img = Path(args.source)
        if sample_img.exists() and sample_img.is_file():
            img = cv2.imread(str(sample_img))
            frames = [img for _ in range(15)]
        else:
            frames = [np.full((240, 320, 3), 120, dtype=np.uint8) for _ in range(15)]
        rows = benchmark_detector(frames)
        print(json.dumps(rows, indent=2))
        return

    _run_source(
        args.source,
        detector,
        cam_res=args.cam_res,
        priority_only=args.priority_only,
        skip_frames=args.skip,
        no_track=args.no_track,
    )


if __name__ == "__main__":
    main()
