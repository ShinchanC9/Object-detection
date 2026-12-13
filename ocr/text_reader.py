"""Minimal, optimal OCR & Text Recognition module for AI Smart Spectacles (Member 3)."""

from __future__ import annotations

import os
from pathlib import Path
import re
import time
from typing import Any, Iterable, Optional, Sequence, Union

import cv2
import numpy as np
import torch

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("EASYOCR_MODULE_PATH", str(MODELS_DIR))

import easyocr  # noqa: E402

DEFAULT_LANGUAGES = ("en",)
MIN_BLUR_VAR = 35.0
MIN_BRIGHTNESS = 25.0
MAX_BRIGHTNESS = 240.0
TARGET_MIN_DIM = 640
TARGET_MAX_DIM = 1600
MIN_CONFIDENCE = 0.25

_MULTI_SPACE_RE = re.compile(r"[ \t\r\f\v]+")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.;:!?%])")
_NOISE_CHARS_RE = re.compile(r"[|~`^_\\]+")

ImageInput = Union[np.ndarray, str, Path]


def load_image(source: ImageInput) -> np.ndarray:
    """Validate an in-memory NumPy frame or load an image from disk."""
    if isinstance(source, np.ndarray):
        if source.size == 0:
            raise ValueError("Input frame is empty.")
        return source
    path = Path(source)
    image = cv2.imread(str(path))
    if image is None or image.size == 0:
        raise FileNotFoundError(f"Could not load valid image from: {path}")
    return image


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert BGR/BGRA image to uint8 grayscale."""
    if image.ndim == 2:
        return image.astype(np.uint8, copy=False)
    code = cv2.COLOR_BGRA2GRAY if image.shape[2] == 4 else cv2.COLOR_BGR2GRAY
    return cv2.cvtColor(image, code)


def score_frame_quality(frame: np.ndarray) -> dict[str, Any]:
    """Score frame sharpness, brightness, and suitability for OCR (Task 1)."""
    if frame is None or frame.size == 0:
        return {"blur": 0.0, "brightness": 0.0, "score": 0.0, "suitable": False}

    gray = to_grayscale(frame)
    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))
    suitable = blur >= MIN_BLUR_VAR and MIN_BRIGHTNESS <= brightness <= MAX_BRIGHTNESS and contrast >= 10.0

    score = 0.60 * min(blur / 250.0, 1.0) + 0.25 * min(contrast / 70.0, 1.0) + 0.15 * max(
        0.0, 1.0 - abs(brightness - 128.0) / 128.0
    )
    return {
        "blur": round(blur, 2),
        "brightness": round(brightness, 2),
        "score": round(score, 4),
        "suitable": suitable,
    }


def select_best_frame(frames: Iterable[np.ndarray]) -> tuple[np.ndarray, dict[str, Any]]:
    """Select the sharpest, best-exposed frame from candidate camera frames (Task 1)."""
    best_frame: Optional[np.ndarray] = None
    best_q: Optional[dict[str, Any]] = None

    for frame in frames:
        if frame is None or frame.size == 0:
            continue
        q = score_frame_quality(frame)
        if best_q is None or (q["suitable"], q["score"]) > (best_q["suitable"], best_q["score"]):
            best_frame, best_q = frame, q

    if best_frame is None or best_q is None:
        raise ValueError("No valid frames provided.")
    return best_frame, best_q


def resize_for_ocr(image: np.ndarray) -> np.ndarray:
    """Scale image preserving aspect ratio within [TARGET_MIN_DIM, TARGET_MAX_DIM]."""
    h, w = image.shape[:2]
    largest = max(h, w)
    scale = 1.0
    if largest < TARGET_MIN_DIM:
        scale = TARGET_MIN_DIM / float(largest)
    elif largest > TARGET_MAX_DIM:
        scale = TARGET_MAX_DIM / float(largest)
    if abs(scale - 1.0) < 1e-3:
        return image
    interp = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
    return cv2.resize(image, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))), interpolation=interp)


def reduce_noise(image: np.ndarray) -> np.ndarray:
    """Apply edge-preserving bilateral noise reduction."""
    return cv2.bilateralFilter(to_grayscale(image), d=5, sigmaColor=50, sigmaSpace=50)


def enhance_contrast(image: np.ndarray, clip_limit: float = 2.0) -> np.ndarray:
    """Apply CLAHE local contrast enhancement."""
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    return clahe.apply(to_grayscale(image))


def apply_thresholding(image: np.ndarray, method: str = "adaptive") -> np.ndarray:
    """Apply adaptive Gaussian or Otsu thresholding."""
    gray = to_grayscale(image)
    if method == "otsu":
        return cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 11)


def sharpen_image(image: np.ndarray, strength: float = 1.2) -> np.ndarray:
    """Sharpen text edges using unsharp masking."""
    gray = to_grayscale(image)
    blurred = cv2.GaussianBlur(gray, (0, 0), sigmaX=1.5)
    return cv2.addWeighted(gray, 1.0 + strength, blurred, -strength, 0)


def preprocess_image(image: np.ndarray, mode: str = "clahe") -> np.ndarray:
    """Prepare image for OCR using one of: raw, grayscale, clahe, sharpen, adaptive, otsu."""
    resized = resize_for_ocr(image)
    if mode == "raw":
        return resized
    if mode == "grayscale":
        return to_grayscale(resized)
    if mode == "clahe":
        return enhance_contrast(reduce_noise(resized))
    if mode == "sharpen":
        return sharpen_image(enhance_contrast(resized))
    if mode in ("adaptive", "otsu"):
        return apply_thresholding(cv2.GaussianBlur(to_grayscale(resized), (3, 3), 0), method=mode)
    raise ValueError(f"Unsupported preprocessing mode: {mode}")


def clean_text(text: str) -> str:
    """Normalize whitespace, quotes, and strip OCR symbol noise (Task 4)."""
    if not text:
        return ""
    cleaned = text.replace("\u2018", "'").replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    cleaned = _NOISE_CHARS_RE.sub(" ", cleaned)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned).strip()
    cleaned = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", cleaned)
    return cleaned if any(ch.isalnum() for ch in cleaned) else ""


def group_reading_order(regions: Sequence[dict[str, Any]]) -> list[str]:
    """Group bounding-box detections into top-to-bottom, left-to-right lines."""
    if not regions:
        return []
    lines: list[list[dict[str, Any]]] = []
    for reg in sorted(regions, key=lambda r: (r["yc"], r["x1"])):
        placed = False
        for line in lines:
            ref_y = sum(r["yc"] for r in line) / len(line)
            ref_h = sum(r["h"] for r in line) / len(line)
            if abs(reg["yc"] - ref_y) <= max(ref_h, reg["h"]) * 0.55:
                line.append(reg)
                placed = True
                break
        if not placed:
            lines.append([reg])

    lines.sort(key=lambda line: sum(r["yc"] for r in line) / len(line))
    return [
        clean_text(" ".join(r["text"] for r in sorted(line, key=lambda r: r["x1"])))
        for line in lines
    ]


def format_for_voice(lines: Sequence[str]) -> str:
    """Combine cleaned lines into natural speech-ready text for Member 4 TTS."""
    items = [line for line in (clean_text(ln) for ln in lines) if line]
    if len(items) <= 1:
        return items[0] if items else ""

    merged = [items[0]]
    for nxt in items[1:]:
        prev = merged[-1]
        if prev.endswith("-") and len(prev) > 1 and nxt[0].islower():
            merged[-1] = prev[:-1] + nxt
        elif not prev.endswith((".", "!", "?", ":", ";")) and nxt[0].islower():
            merged[-1] = f"{prev} {nxt}"
        else:
            if not prev.endswith((".", "!", "?", ":", ";")):
                merged[-1] = f"{prev}."
            merged.append(nxt)
    return _MULTI_SPACE_RE.sub(" ", " ".join(merged)).strip()


def process_detections(
    raw_results: Sequence[tuple[Any, str, float]],
    min_confidence: float = MIN_CONFIDENCE,
) -> dict[str, Any]:
    """Filter raw EasyOCR output, sort into reading order, and compute weighted confidence."""
    regions: list[dict[str, Any]] = []
    for bbox, raw_text, conf in raw_results:
        if float(conf) < min_confidence:
            continue
        text = clean_text(raw_text)
        if not text:
            continue
        xs = [int(round(pt[0])) for pt in bbox]
        ys = [int(round(pt[1])) for pt in bbox]
        x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
        regions.append(
            {
                "text": text,
                "confidence": round(float(conf), 4),
                "bbox": [x1, y1, x2, y2],
                "x1": x1,
                "yc": 0.5 * (y1 + y2),
                "h": max(1, y2 - y1),
            }
        )

    lines = [ln for ln in group_reading_order(regions) if ln]
    voice_text = format_for_voice(lines)
    total_chars = sum(max(1, len(r["text"])) for r in regions)
    avg_conf = sum(r["confidence"] * max(1, len(r["text"])) for r in regions) / total_chars if regions else 0.0

    return {
        "text": voice_text,
        "confidence": round(avg_conf, 2),
        "lines": lines,
        "regions": [{"text": r["text"], "confidence": r["confidence"], "bbox": r["bbox"]} for r in regions],
    }


class TextReader:
    """EasyOCR-based text recognition engine for Smart Spectacles."""

    def __init__(
        self,
        languages: Sequence[str] = DEFAULT_LANGUAGES,
        gpu: Optional[bool] = None,
        model_dir: Union[str, Path] = MODELS_DIR,
        min_confidence: float = MIN_CONFIDENCE,
    ) -> None:
        self.languages = list(languages)
        self.use_gpu = torch.cuda.is_available() if gpu is None else bool(gpu)
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.min_confidence = float(min_confidence)
        self._reader: Optional[easyocr.Reader] = None

    def load_model(self) -> easyocr.Reader:
        """Initialize and cache the EasyOCR reader."""
        if self._reader is None:
            self._reader = easyocr.Reader(
                self.languages,
                gpu=self.use_gpu,
                model_storage_directory=str(self.model_dir),
                verbose=False,
            )
        return self._reader

    def set_languages(self, languages: Sequence[str]) -> None:
        """Update active recognition languages and reload model if changed."""
        new_langs = list(languages)
        if new_langs != self.languages:
            self.languages = new_langs
            self._reader = None
            self.load_model()

    @staticmethod
    def capture_from_stream(stream_url: str, num_frames: int = 5, timeout_sec: float = 5.0) -> np.ndarray:
        """Grab a short burst from ESP32-CAM HTTP stream and return the sharpest frame."""
        cap = cv2.VideoCapture(stream_url)
        if not cap.isOpened():
            raise ConnectionError(f"Unable to open camera stream: {stream_url}")
        frames: list[np.ndarray] = []
        deadline = time.monotonic() + timeout_sec
        try:
            while len(frames) < max(1, num_frames) and time.monotonic() < deadline:
                ok, frame = cap.read()
                if ok and frame is not None and frame.size > 0:
                    frames.append(frame)
        finally:
            cap.release()
        best, _ = select_best_frame(frames)
        return best

    def _infer(self, img: np.ndarray, threshold: float) -> dict[str, Any]:
        raw = self.load_model().readtext(img, detail=1, paragraph=False)
        return process_detections(raw, min_confidence=threshold)

    def read_text_detailed(
        self,
        image_or_frames: Union[ImageInput, Sequence[np.ndarray]],
        preprocess_mode: str = "auto",
        min_confidence: Optional[float] = None,
    ) -> dict[str, Any]:
        """Run OCR and return text, confidence, lines, bounding boxes, mode, and latency."""
        t0 = time.perf_counter()
        threshold = self.min_confidence if min_confidence is None else float(min_confidence)
        frame = select_best_frame(image_or_frames)[0] if isinstance(image_or_frames, (list, tuple)) else load_image(image_or_frames)

        if preprocess_mode == "auto":
            chosen_mode = "clahe"
            result = self._infer(preprocess_image(frame, "clahe"), threshold)
            if not result["text"] or result["confidence"] < 0.50:
                raw_res = self._infer(preprocess_image(frame, "raw"), threshold)
                if raw_res["confidence"] > result["confidence"] and raw_res["text"]:
                    chosen_mode, result = "raw", raw_res
        else:
            chosen_mode = preprocess_mode
            result = self._infer(preprocess_image(frame, preprocess_mode), threshold)

        return {
            **result,
            "mode": chosen_mode,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def read_text(
        self,
        image_or_frames: Union[ImageInput, Sequence[np.ndarray]],
        preprocess_mode: str = "auto",
        min_confidence: Optional[float] = None,
    ) -> dict[str, Any]:
        """Return Member 4 voice-integration payload: ``{"text": str, "confidence": float}``."""
        detailed = self.read_text_detailed(image_or_frames, preprocess_mode=preprocess_mode, min_confidence=min_confidence)
        return {"text": detailed["text"], "confidence": detailed["confidence"]}

    @staticmethod
    def draw_annotations(image: np.ndarray, detailed_result: dict[str, Any]) -> np.ndarray:
        """Draw detected text bounding boxes and confidence labels onto the resized image."""
        canvas = resize_for_ocr(image).copy()
        if canvas.ndim == 2:
            canvas = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
        for region in detailed_result.get("regions", []):
            x1, y1, x2, y2 = region["bbox"]
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 220, 0), 2)
            cv2.putText(
                canvas,
                f"{region['text']} ({region['confidence']:.2f})",
                (x1, max(18, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 220, 0),
                2,
                cv2.LINE_AA,
            )
        return canvas


_READER_CACHE: dict[tuple[str, ...], TextReader] = {}


def extract_text(
    image_or_frames: Union[ImageInput, Sequence[np.ndarray]],
    languages: Sequence[str] = DEFAULT_LANGUAGES,
    preprocess_mode: str = "auto",
) -> dict[str, Any]:
    """Convenience integration function returning ``{"text": str, "confidence": float}``."""
    key = tuple(languages)
    if key not in _READER_CACHE:
        _READER_CACHE[key] = TextReader(languages=key)
    return _READER_CACHE[key].read_text(image_or_frames, preprocess_mode=preprocess_mode)
