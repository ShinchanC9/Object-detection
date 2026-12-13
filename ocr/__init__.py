"""Member 3 OCR & Text Recognition package for AI Smart Spectacles."""

from ocr.text_reader import (
    TextReader,
    apply_thresholding,
    clean_text,
    enhance_contrast,
    extract_text,
    format_for_voice,
    group_reading_order,
    preprocess_image,
    reduce_noise,
    resize_for_ocr,
    score_frame_quality,
    select_best_frame,
    sharpen_image,
    to_grayscale,
)

__all__ = [
    "TextReader",
    "apply_thresholding",
    "clean_text",
    "enhance_contrast",
    "extract_text",
    "format_for_voice",
    "group_reading_order",
    "preprocess_image",
    "reduce_noise",
    "resize_for_ocr",
    "score_frame_quality",
    "select_best_frame",
    "sharpen_image",
    "to_grayscale",
]
