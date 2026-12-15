"""Image capture quality selection and preprocessing utilities for OCR (Tasks 1 & 2)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

import cv2
import numpy as np

from config import (
    MAX_BRIGHTNESS,
    MIN_BLUR_VARIANCE,
    MIN_BRIGHTNESS,
    OCR_TARGET_MAX_DIM,
    OCR_TARGET_MIN_DIM,
)


@dataclass(frozen=True)
class FrameQuality:
    """Quality metrics used to decide whether a camera frame is suitable for OCR."""

    blur_score: float
    brightness: float
    contrast: float
    overall_score: float
    is_suitable: bool
    reason: str


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert a BGR, BGRA, or grayscale image to a single-channel uint8 grayscale image."""
    if image is None or image.size == 0:
        raise ValueError("Input image is empty.")
    if image.ndim == 2:
        return image.astype(np.uint8, copy=False)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    raise ValueError(f"Unsupported image shape for grayscale conversion: {image.shape}")


def score_frame_quality(
    frame: np.ndarray,
    min_blur_var: float = MIN_BLUR_VARIANCE,
    min_brightness: float = MIN_BRIGHTNESS,
    max_brightness: float = MAX_BRIGHTNESS,
) -> FrameQuality:
    """Evaluate frame sharpness, brightness, and contrast for OCR suitability."""
    if frame is None or frame.size == 0:
        return FrameQuality(0.0, 0.0, 0.0, 0.0, False, "empty_frame")

    gray = to_grayscale(frame)
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))

    reasons = []
    if blur_score < min_blur_var:
        reasons.append("too_blurry")
    if brightness < min_brightness:
        reasons.append("too_dark")
    elif brightness > max_brightness:
        reasons.append("overexposed")
    if contrast < 10.0:
        reasons.append("low_contrast")

    # Normalized composite score favoring sharp, well-contrasted, balanced-exposure frames
    blur_norm = min(blur_score / 250.0, 1.0)
    contrast_norm = min(contrast / 70.0, 1.0)
    exposure_penalty = abs(brightness - 128.0) / 128.0
    exposure_norm = max(0.0, 1.0 - 0.6 * exposure_penalty)
    overall_score = round(0.55 * blur_norm + 0.30 * contrast_norm + 0.15 * exposure_norm, 4)

    return FrameQuality(
        blur_score=round(blur_score, 2),
        brightness=round(brightness, 2),
        contrast=round(contrast, 2),
        overall_score=overall_score,
        is_suitable=len(reasons) == 0,
        reason="ok" if not reasons else ",".join(reasons),
    )


def select_best_frame(
    frames: Iterable[np.ndarray],
    min_blur_var: float = MIN_BLUR_VARIANCE,
) -> tuple[Optional[np.ndarray], Optional[FrameQuality]]:
    """Select the sharpest, best-exposed frame from a sequence of candidate frames."""
    best_frame: Optional[np.ndarray] = None
    best_quality: Optional[FrameQuality] = None

    for frame in frames:
        if frame is None or frame.size == 0:
            continue
        quality = score_frame_quality(frame, min_blur_var=min_blur_var)
        if best_quality is None:
            best_frame, best_quality = frame, quality
            continue
        # Prefer suitable frames over unsuitable ones, then compare overall score
        if (quality.is_suitable and not best_quality.is_suitable) or (
            quality.is_suitable == best_quality.is_suitable
            and quality.overall_score > best_quality.overall_score
        ):
            best_frame, best_quality = frame, quality

    return best_frame, best_quality


def resize_for_ocr(
    image: np.ndarray,
    min_dim: int = OCR_TARGET_MIN_DIM,
    max_dim: int = OCR_TARGET_MAX_DIM,
) -> np.ndarray:
    """Resize image preserving aspect ratio so text is large enough without excess compute."""
    if image is None or image.size == 0:
        raise ValueError("Input image is empty.")
    height, width = image.shape[:2]
    largest = max(height, width)
    if largest == 0:
        raise ValueError("Image has zero dimension.")

    scale = 1.0
    if largest < min_dim:
        scale = min_dim / float(largest)
    elif largest > max_dim:
        scale = max_dim / float(largest)

    if abs(scale - 1.0) < 1e-3:
        return image

    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))
    interp = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
    return cv2.resize(image, (new_w, new_h), interpolation=interp)


def reduce_noise(image: np.ndarray, method: str = "bilateral") -> np.ndarray:
    """Apply edge-preserving or smoothing noise reduction to an image."""
    gray = to_grayscale(image)
    if method == "bilateral":
        return cv2.bilateralFilter(gray, d=5, sigmaColor=50, sigmaSpace=50)
    if method == "gaussian":
        return cv2.GaussianBlur(gray, (3, 3), 0)
    if method == "median":
        return cv2.medianBlur(gray, 3)
    if method == "nlm":
        return cv2.fastNlMeansDenoising(gray, None, h=10, templateWindowSize=7, searchWindowSize=21)
    raise ValueError(f"Unknown noise reduction method: {method}")


def enhance_contrast(
    image: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Improve local contrast using CLAHE (Contrast Limited Adaptive Histogram Equalization)."""
    gray = to_grayscale(image)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return clahe.apply(gray)


def apply_thresholding(image: np.ndarray, method: str = "adaptive") -> np.ndarray:
    """Binarize a grayscale image using adaptive Gaussian or Otsu thresholding."""
    gray = to_grayscale(image)
    if method == "adaptive":
        return cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            blockSize=31,
            C=11,
        )
    if method == "otsu":
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return binary
    raise ValueError(f"Unknown thresholding method: {method}")


def sharpen_image(image: np.ndarray, strength: float = 1.4) -> np.ndarray:
    """Sharpen text strokes using unsharp masking."""
    gray = to_grayscale(image)
    blurred = cv2.GaussianBlur(gray, (0, 0), sigmaX=1.5)
    return cv2.addWeighted(gray, 1.0 + strength, blurred, -strength, 0)


def deskew_image(image: np.ndarray, max_angle: float = 20.0) -> np.ndarray:
    """Estimate small skew angle via minAreaRect on text edges and rotate upright."""
    if image is None or image.size == 0:
        raise ValueError("Input image is empty.")
    gray = to_grayscale(image)
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    coords = np.column_stack(np.where(edges > 0))
    if len(coords) < 80:
        return image

    # coords are (row, col) -> flip to (x, y)
    pts = coords[:, ::-1].astype(np.float32)
    angle = cv2.minAreaRect(pts)[-1]
    if angle < -45.0:
        angle = 90.0 + angle
    elif angle > 45.0:
        angle = angle - 90.0

    # Ignore negligible tilt (< 1.5 deg) or extreme false angles (> max_angle)
    if abs(angle) < 1.5 or abs(angle) > max_angle:
        return image

    h, w = image.shape[:2]
    center = (w * 0.5, h * 0.5)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    border_val = int(np.median(gray)) if image.ndim == 2 else tuple(int(v) for v in np.median(image, axis=(0, 1)))
    return cv2.warpAffine(
        image,
        matrix,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_val,
    )


def preprocess_image(image: np.ndarray, mode: str = "auto") -> np.ndarray:
    """Prepare an input frame for EasyOCR according to the selected pipeline mode.

    Supported modes:
    - ``raw``: resize only (keeps color for colored signboards).
    - ``grayscale``: resize + grayscale.
    - ``clahe`` / ``auto``: resize + grayscale + light bilateral denoise + CLAHE contrast.
    - ``sharpen``: resize + grayscale + CLAHE + unsharp mask.
    - ``deskew``: resize + auto-deskew + grayscale + bilateral denoise + CLAHE contrast.
    - ``adaptive_thresh``: resize + grayscale + denoise + adaptive Gaussian thresholding.
    - ``otsu``: resize + grayscale + Gaussian denoise + Otsu thresholding.
    - ``document``: resize + grayscale + CLAHE + sharpen + mild denoise.
    """
    if image is None or image.size == 0:
        raise ValueError("Input image is empty.")

    resized = resize_for_ocr(image)

    if mode == "raw":
        return resized
    if mode == "grayscale":
        return to_grayscale(resized)
    if mode in ("auto", "clahe"):
        denoised = reduce_noise(resized, method="bilateral")
        return enhance_contrast(denoised, clip_limit=2.0)
    if mode == "deskew":
        upright = deskew_image(resized)
        denoised = reduce_noise(upright, method="bilateral")
        return enhance_contrast(denoised, clip_limit=2.0)
    if mode == "sharpen":
        contrasted = enhance_contrast(resized, clip_limit=2.0)
        return sharpen_image(contrasted, strength=1.2)
    if mode == "document":
        denoised = reduce_noise(resized, method="bilateral")
        contrasted = enhance_contrast(denoised, clip_limit=2.2)
        return sharpen_image(contrasted, strength=1.0)
    if mode == "adaptive_thresh":
        denoised = reduce_noise(resized, method="gaussian")
        return apply_thresholding(denoised, method="adaptive")
    if mode == "otsu":
        denoised = reduce_noise(resized, method="gaussian")
        return apply_thresholding(denoised, method="otsu")

    raise ValueError(f"Unsupported preprocessing mode: {mode}")
