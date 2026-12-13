"""Member 3 OCR & Text Recognition package for AI Smart Spectacles."""

from ocr.preprocessing import (
    FrameQuality,
    apply_thresholding,
    enhance_contrast,
    preprocess_image,
    reduce_noise,
    resize_for_ocr,
    score_frame_quality,
    select_best_frame,
    sharpen_image,
    to_grayscale,
)
from ocr.text_processing import (
    OCRRegion,
    clean_extracted_text,
    combine_text_regions,
    format_for_voice,
    process_ocr_results,
)
from ocr.text_reader import TextReader, extract_text

__all__ = [
    "FrameQuality",
    "OCRRegion",
    "TextReader",
    "apply_thresholding",
    "clean_extracted_text",
    "combine_text_regions",
    "enhance_contrast",
    "extract_text",
    "format_for_voice",
    "preprocess_image",
    "process_ocr_results",
    "reduce_noise",
    "resize_for_ocr",
    "score_frame_quality",
    "select_best_frame",
    "sharpen_image",
    "to_grayscale",
]
