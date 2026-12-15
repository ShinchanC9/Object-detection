"""Text cleaning, spatial reading-order grouping, and voice formatting (Task 4)."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Sequence

from config import LINE_GROUP_Y_RATIO, MIN_CONFIDENCE_THRESHOLD

# Patterns compiled once for efficiency
_MULTI_SPACE_RE = re.compile(r"[ \t\r\f\v]+")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.;:!?%])")
_OPEN_BRACKET_SPACE_RE = re.compile(r"([(\[{])\s+")
_CLOSE_BRACKET_SPACE_RE = re.compile(r"\s+([)\]}])")
_NOISE_CHARS_RE = re.compile(r"[|~`^_\\]+")
_REPEATED_PUNCT_RE = re.compile(r"([.,!?])\1{2,}")


@dataclass(frozen=True)
class OCRRegion:
    """Single detected text region with bounding box, text, and confidence."""

    text: str
    confidence: float
    polygon: list[list[int]]
    x_min: int
    y_min: int
    x_max: int
    y_max: int

    @property
    def y_center(self) -> float:
        return 0.5 * (self.y_min + self.y_max)

    @property
    def height(self) -> int:
        return max(1, self.y_max - self.y_min)

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "confidence": round(self.confidence, 4),
            "bbox": [self.x_min, self.y_min, self.x_max, self.y_max],
            "polygon": self.polygon,
        }


def clean_extracted_text(text: str) -> str:
    """Clean OCR artifacts, stray symbols, and irregular whitespace from text."""
    if not text:
        return ""

    cleaned = text.replace("\u2018", "'").replace("\u2019", "'")
    cleaned = cleaned.replace("\u201c", '"').replace("\u201d", '"')
    cleaned = cleaned.replace("\u2013", "-").replace("\u2014", "-")
    cleaned = _NOISE_CHARS_RE.sub(" ", cleaned)
    cleaned = _REPEATED_PUNCT_RE.sub(r"\1", cleaned)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned).strip()
    cleaned = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", cleaned)
    cleaned = _OPEN_BRACKET_SPACE_RE.sub(r"\1", cleaned)
    cleaned = _CLOSE_BRACKET_SPACE_RE.sub(r"\1", cleaned)

    # Drop isolated non-alphanumeric noise fragments (except common symbols like & or -)
    if cleaned and not any(ch.isalnum() for ch in cleaned):
        return ""

    return cleaned.strip()


def _parse_region(bbox: Sequence[Sequence[float]], text: str, confidence: float) -> OCRRegion | None:
    """Convert raw EasyOCR output into a normalized OCRRegion."""
    cleaned = clean_extracted_text(text)
    if not cleaned:
        return None

    xs = [int(round(pt[0])) for pt in bbox]
    ys = [int(round(pt[1])) for pt in bbox]
    polygon = [[int(round(pt[0])), int(round(pt[1]))] for pt in bbox]

    return OCRRegion(
        text=cleaned,
        confidence=float(confidence),
        polygon=polygon,
        x_min=min(xs),
        y_min=min(ys),
        x_max=max(xs),
        y_max=max(ys),
    )


def _split_into_columns(regions: Sequence[OCRRegion]) -> list[list[OCRRegion]]:
    """Split regions into left-to-right columns when a clear vertical gutter exists.

    A gutter exists when no region spans across an x-gap that is at least 1.5x the
    median character/line height and both sides contain at least 2 multi-line regions.
    """
    if len(regions) < 4:
        return [list(regions)]

    min_x = min(r.x_min for r in regions)
    max_x = max(r.x_max for r in regions)
    total_w = max_x - min_x
    if total_w <= 0:
        return [list(regions)]

    # Build horizontal coverage intervals across [min_x, max_x]
    intervals = sorted((r.x_min, r.x_max) for r in regions)
    merged: list[list[int]] = [[intervals[0][0], intervals[0][1]]]
    for start, end in intervals[1:]:
        if start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])

    if len(merged) < 2:
        return [list(regions)]

    median_h = sorted(r.height for r in regions)[len(regions) // 2]
    min_gutter = max(int(median_h * 1.5), int(total_w * 0.06))

    split_points: list[float] = []
    for idx in range(len(merged) - 1):
        gap = merged[idx + 1][0] - merged[idx][1]
        if gap >= min_gutter:
            split_points.append(0.5 * (merged[idx][1] + merged[idx + 1][0]))

    if not split_points:
        return [list(regions)]

    columns: list[list[OCRRegion]] = [[] for _ in range(len(split_points) + 1)]
    for r in regions:
        cx = 0.5 * (r.x_min + r.x_max)
        col_idx = 0
        while col_idx < len(split_points) and cx > split_points[col_idx]:
            col_idx += 1
        columns[col_idx].append(r)

    non_empty = [col for col in columns if col]
    # Require >=2 vertical lines in at least two columns so single-line headers/gaps aren't split
    multi_line_cols = sum(
        1 for col in non_empty
        if len(col) >= 2 and (max(r.y_center for r in col) - min(r.y_center for r in col)) > median_h
    )
    if multi_line_cols < 2:
        return [list(regions)]
    return non_empty


def combine_text_regions(
    regions: Sequence[OCRRegion],
    y_tolerance_ratio: float = LINE_GROUP_Y_RATIO,
    column_aware: bool = True,
) -> list[str]:
    """Group OCR regions into reading-order lines (column-aware, top-to-bottom, left-to-right)."""
    if not regions:
        return []

    groups = _split_into_columns(regions) if column_aware else [list(regions)]
    combined_lines: list[str] = []

    for group in groups:
        sorted_by_y = sorted(group, key=lambda r: (r.y_center, r.x_min))
        lines: list[list[OCRRegion]] = []

        for region in sorted_by_y:
            placed = False
            for line in lines:
                ref_y = sum(r.y_center for r in line) / len(line)
                ref_h = sum(r.height for r in line) / len(line)
                tolerance = max(ref_h, region.height) * y_tolerance_ratio
                if abs(region.y_center - ref_y) <= tolerance:
                    line.append(region)
                    placed = True
                    break
            if not placed:
                lines.append([region])

        # Sort lines vertically by center, and tokens within each line left-to-right
        lines.sort(key=lambda line: sum(r.y_center for r in line) / len(line))
        for line in lines:
            line.sort(key=lambda r: r.x_min)
            line_text = clean_extracted_text(" ".join(r.text for r in line))
            if line_text:
                combined_lines.append(line_text)

    return combined_lines


def format_for_voice(lines: Sequence[str]) -> str:
    """Combine cleaned lines into natural, readable text suitable for TTS output."""
    non_empty = [clean_extracted_text(line) for line in lines if clean_extracted_text(line)]
    if not non_empty:
        return ""
    if len(non_empty) == 1:
        return non_empty[0]

    merged_parts: list[str] = [non_empty[0]]
    for next_line in non_empty[1:]:
        prev = merged_parts[-1]
        # De-hyphenate wrapped words at line breaks
        if prev.endswith("-") and len(prev) > 1 and next_line[0].islower():
            merged_parts[-1] = prev[:-1] + next_line
        # Join sentence continuations smoothly
        elif not prev.endswith((".", "!", "?", ":", ";")) and next_line[0].islower():
            merged_parts[-1] = f"{prev} {next_line}"
        else:
            if not prev.endswith((".", "!", "?", ":", ";")):
                merged_parts[-1] = f"{prev}."
            merged_parts.append(next_line)

    return _MULTI_SPACE_RE.sub(" ", " ".join(merged_parts)).strip()


def compute_overall_confidence(regions: Sequence[OCRRegion]) -> float:
    """Compute character-length-weighted confidence across detected text regions."""
    if not regions:
        return 0.0
    total_weight = sum(max(1, len(r.text)) for r in regions)
    weighted_sum = sum(r.confidence * max(1, len(r.text)) for r in regions)
    return round(weighted_sum / total_weight, 4)


def process_ocr_results(
    raw_results: Sequence[tuple[Any, str, float]],
    min_confidence: float = MIN_CONFIDENCE_THRESHOLD,
    y_tolerance_ratio: float = LINE_GROUP_Y_RATIO,
) -> dict[str, Any]:
    """Filter, clean, group, and format raw EasyOCR detections for downstream voice output."""
    regions: list[OCRRegion] = []
    for item in raw_results:
        if len(item) < 3:
            continue
        bbox, text, conf = item[0], item[1], float(item[2])
        if conf < min_confidence:
            continue
        parsed = _parse_region(bbox, text, conf)
        if parsed is not None:
            regions.append(parsed)

    lines = combine_text_regions(regions, y_tolerance_ratio=y_tolerance_ratio)
    voice_text = format_for_voice(lines)
    overall_conf = compute_overall_confidence(regions)

    return {
        "text": voice_text,
        "confidence": round(overall_conf, 2),
        "raw_confidence": overall_conf,
        "lines": lines,
        "regions": [r.to_dict() for r in regions],
    }
