"""Main OCR & Text Recognition module for AI Smart Spectacles (Member 3)."""

from __future__ import annotations

import os
from pathlib import Path
import time
from typing import Any, Iterable, Optional, Sequence, Union

import cv2
import numpy as np
import torch

from config import (
    CAMERA_STREAM_URL,
    CAMERA_TIMEOUT_SEC,
    DEFAULT_LANGUAGES,
    DEFAULT_PREPROCESS_MODE,
    MIN_BLUR_VARIANCE,
    MIN_CONFIDENCE_THRESHOLD,
    MODELS_DIR,
    USE_GPU_IF_AVAILABLE,
)

# Ensure EasyOCR uses the project models directory on D: drive before importing easyocr
MODELS_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("EASYOCR_MODULE_PATH", str(MODELS_DIR))

import easyocr  # noqa: E402

from ocr.preprocessing import (  # noqa: E402
    FrameQuality,
    preprocess_image,
    resize_for_ocr,
    score_frame_quality,
    select_best_frame,
)
from ocr.text_processing import process_ocr_results  # noqa: E402

ImageInput = Union[np.ndarray, str, Path]


def load_image(source: ImageInput) -> np.ndarray:
    """Load an image from disk path or validate an existing NumPy BGR/grayscale frame."""
    if isinstance(source, np.ndarray):
        if source.size == 0:
            raise ValueError("Provided NumPy image frame is empty.")
        return source
    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"Image file not found: {path}")
    image = cv2.imread(str(path))
    if image is None or image.size == 0:
        raise ValueError(f"Failed to decode image file: {path}")
    return image


class TextReader:
    """Optical Character Recognition engine for signboards, notices, and documents."""

    def __init__(
        self,
        languages: Optional[Sequence[str]] = None,
        gpu: Optional[bool] = None,
        model_storage_dir: Union[str, Path] = MODELS_DIR,
        min_confidence: float = MIN_CONFIDENCE_THRESHOLD,
        download_enabled: bool = True,
    ) -> None:
        self.languages = list(languages or DEFAULT_LANGUAGES)
        self.use_gpu = (
            torch.cuda.is_available()
            if gpu is None and USE_GPU_IF_AVAILABLE
            else bool(gpu)
        )
        self.device = "cuda" if self.use_gpu else "cpu"
        self.model_storage_dir = Path(model_storage_dir)
        self.model_storage_dir.mkdir(parents=True, exist_ok=True)
        self.min_confidence = float(min_confidence)
        self.download_enabled = download_enabled
        self._reader: Optional[easyocr.Reader] = None

    def load_model(self) -> easyocr.Reader:
        """Initialize and cache the pretrained EasyOCR reader."""
        if self._reader is None:
            self._reader = easyocr.Reader(
                self.languages,
                gpu=self.use_gpu,
                model_storage_directory=str(self.model_storage_dir),
                download_enabled=self.download_enabled,
                verbose=False,
            )
        return self._reader

    def set_languages(self, languages: Sequence[str]) -> None:
        """Switch active OCR languages and reload the EasyOCR model if changed."""
        new_langs = list(languages)
        if new_langs != self.languages:
            self.languages = new_langs
            self._reader = None
            self.load_model()

    @staticmethod
    def select_suitable_frame(
        frames: Iterable[np.ndarray],
        min_blur_var: float = MIN_BLUR_VARIANCE,
    ) -> tuple[np.ndarray, FrameQuality]:
        """Select the sharpest, well-exposed frame from a burst of camera frames."""
        best_frame, quality = select_best_frame(frames, min_blur_var=min_blur_var)
        if best_frame is None or quality is None:
            raise ValueError("No valid frames available for OCR.")
        return best_frame, quality

    @staticmethod
    def capture_from_stream(
        stream_url: str = CAMERA_STREAM_URL,
        num_frames: int = 5,
        timeout_sec: float = CAMERA_TIMEOUT_SEC,
    ) -> tuple[np.ndarray, FrameQuality]:
        """Capture a short burst of frames from the ESP32-CAM HTTP stream and pick the best."""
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

        if not frames:
            raise TimeoutError(
                f"Connected to {stream_url} but received no valid frames within {timeout_sec}s."
            )
        return TextReader.select_suitable_frame(frames)

    def _run_ocr_on_array(
        self,
        processed_image: np.ndarray,
        min_confidence: float,
    ) -> dict[str, Any]:
        """Run EasyOCR on a prepared image array and format results."""
        reader = self.load_model()
        raw_results = reader.readtext(processed_image, detail=1, paragraph=False)
        return process_ocr_results(raw_results, min_confidence=min_confidence)

    @staticmethod
    def _score_candidate(result: dict[str, Any]) -> float:
        """Rank candidate preprocessing results by confidence and recognized text substance."""
        text = result.get("text", "")
        if not text:
            return 0.0
        alnum_count = sum(1 for ch in text if ch.isalnum())
        if alnum_count == 0:
            return 0.0
        conf = float(result.get("raw_confidence", result.get("confidence", 0.0)))
        length_factor = min(alnum_count / 12.0, 1.5)
        return conf * (0.6 + 0.4 * length_factor)

    def read_text_detailed(
        self,
        image_or_frames: Union[ImageInput, Sequence[np.ndarray]],
        preprocess_mode: str = DEFAULT_PREPROCESS_MODE,
        min_confidence: Optional[float] = None,
        require_suitable_frame: bool = False,
    ) -> dict[str, Any]:
        """Run full OCR pipeline and return text, confidence, regions, and diagnostics."""
        t0 = time.perf_counter()
        threshold = self.min_confidence if min_confidence is None else float(min_confidence)

        if isinstance(image_or_frames, (list, tuple)):
            frame, quality = self.select_suitable_frame(image_or_frames)
        else:
            frame = load_image(image_or_frames)
            quality = score_frame_quality(frame)

        if require_suitable_frame and not quality.is_suitable:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return {
                "text": "",
                "confidence": 0.0,
                "raw_confidence": 0.0,
                "lines": [],
                "regions": [],
                "preprocess_mode": preprocess_mode,
                "frame_quality": quality.__dict__,
                "languages": list(self.languages),
                "device": self.device,
                "latency_ms": latency_ms,
                "skipped_reason": quality.reason,
            }

        if preprocess_mode != "auto":
            prepared = preprocess_image(frame, mode=preprocess_mode)
            best_result = self._run_ocr_on_array(prepared, threshold)
            chosen_mode = preprocess_mode
        else:
            # Start with CLAHE-enhanced grayscale; fall back to raw/sharpen if confidence is low
            candidates: list[tuple[str, dict[str, Any]]] = []
            clahe_img = preprocess_image(frame, mode="clahe")
            clahe_res = self._run_ocr_on_array(clahe_img, threshold)
            candidates.append(("clahe", clahe_res))

            if not clahe_res["text"] or clahe_res["raw_confidence"] < 0.65:
                for fallback_mode in ("raw", "sharpen"):
                    fb_img = preprocess_image(frame, mode=fallback_mode)
                    fb_res = self._run_ocr_on_array(fb_img, threshold)
                    candidates.append((fallback_mode, fb_res))

            chosen_mode, best_result = max(
                candidates,
                key=lambda item: self._score_candidate(item[1]),
            )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "text": best_result["text"],
            "confidence": best_result["confidence"],
            "raw_confidence": best_result["raw_confidence"],
            "lines": best_result["lines"],
            "regions": best_result["regions"],
            "preprocess_mode": chosen_mode,
            "frame_quality": quality.__dict__,
            "languages": list(self.languages),
            "device": self.device,
            "latency_ms": latency_ms,
        }

    def read_text(
        self,
        image_or_frames: Union[ImageInput, Sequence[np.ndarray]],
        preprocess_mode: str = DEFAULT_PREPROCESS_MODE,
        min_confidence: Optional[float] = None,
    ) -> dict[str, Any]:
        """Return voice-module-compatible OCR output: ``{"text": str, "confidence": float}``."""
        detailed = self.read_text_detailed(
            image_or_frames=image_or_frames,
            preprocess_mode=preprocess_mode,
            min_confidence=min_confidence,
        )
        return {
            "text": detailed["text"],
            "confidence": detailed["confidence"],
        }

    @staticmethod
    def draw_annotations(
        image: np.ndarray,
        detailed_result: dict[str, Any],
    ) -> np.ndarray:
        """Render bounding boxes and confidence labels onto a resized copy of the image."""
        canvas = resize_for_ocr(image).copy()
        if canvas.ndim == 2:
            canvas = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)

        for region in detailed_result.get("regions", []):
            pts = np.array(region["polygon"], dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(canvas, [pts], isClosed=True, color=(0, 220, 0), thickness=2)
            x_min, y_min = region["bbox"][0], region["bbox"][1]
            label = f"{region['text']} ({region['confidence']:.2f})"
            cv2.putText(
                canvas,
                label,
                (x_min, max(18, y_min - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 220, 0),
                2,
                cv2.LINE_AA,
            )
        return canvas


_DEFAULT_READERS: dict[tuple[str, ...], TextReader] = {}


def extract_text(
    image_or_frames: Union[ImageInput, Sequence[np.ndarray]],
    languages: Optional[Sequence[str]] = None,
    preprocess_mode: str = DEFAULT_PREPROCESS_MODE,
) -> dict[str, Any]:
    """Convenience integration function returning ``{"text": str, "confidence": float}``."""
    lang_key = tuple(languages or DEFAULT_LANGUAGES)
    if lang_key not in _DEFAULT_READERS:
        _DEFAULT_READERS[lang_key] = TextReader(languages=lang_key)
    return _DEFAULT_READERS[lang_key].read_text(
        image_or_frames=image_or_frames,
        preprocess_mode=preprocess_mode,
    )
