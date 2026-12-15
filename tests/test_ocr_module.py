"""Unit and integration tests for Member 3 OCR & Text Recognition module."""

from __future__ import annotations

from pathlib import Path
import sys

import cv2
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import SAMPLE_IMAGES_DIR  # noqa: E402
from ocr.preprocessing import (  # noqa: E402
    apply_thresholding,
    deskew_image,
    enhance_contrast,
    preprocess_image,
    reduce_noise,
    resize_for_ocr,
    score_frame_quality,
    select_best_frame,
    sharpen_image,
    to_grayscale,
)
from ocr.text_processing import (  # noqa: E402
    OCRRegion,
    clean_extracted_text,
    combine_text_regions,
    format_for_voice,
    process_ocr_results,
)
from ocr.text_reader import TextReader  # noqa: E402
from tests.generate_samples import generate_all_samples  # noqa: E402


@pytest.fixture(scope="module")
def sample_dir() -> Path:
    generate_all_samples(SAMPLE_IMAGES_DIR)
    return SAMPLE_IMAGES_DIR


@pytest.fixture(scope="module")
def ocr_reader() -> TextReader:
    reader = TextReader(languages=["en"])
    reader.load_model()
    return reader


def test_frame_quality_and_selection(sample_dir: Path) -> None:
    blurry = cv2.imread(str(sample_dir / "burst_frame_blurry.png"))
    dark = cv2.imread(str(sample_dir / "burst_frame_dark.png"))
    sharp = cv2.imread(str(sample_dir / "burst_frame_sharp.png"))

    q_blurry = score_frame_quality(blurry)
    q_dark = score_frame_quality(dark)
    q_sharp = score_frame_quality(sharp)

    assert not q_blurry.is_suitable
    assert "too_blurry" in q_blurry.reason
    assert not q_dark.is_suitable
    assert "too_dark" in q_dark.reason
    assert q_sharp.is_suitable

    best, best_q = select_best_frame([blurry, dark, sharp])
    assert best is not None and best_q is not None
    assert best_q.is_suitable
    assert best_q.overall_score == q_sharp.overall_score


def test_preprocessing_pipeline_modes() -> None:
    img = np.full((300, 500, 3), 240, dtype=np.uint8)
    cv2.putText(img, "ROOM 101", (40, 170), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (20, 20, 20), 4)

    assert to_grayscale(img).ndim == 2
    resized = resize_for_ocr(img, min_dim=640, max_dim=1600)
    assert max(resized.shape[:2]) == 640
    assert reduce_noise(img, method="bilateral").ndim == 2
    assert enhance_contrast(img).ndim == 2
    assert apply_thresholding(img, method="adaptive").ndim == 2
    assert apply_thresholding(img, method="otsu").ndim == 2
    assert sharpen_image(img).ndim == 2

    for mode in ("raw", "grayscale", "clahe", "deskew", "sharpen", "document", "adaptive_thresh", "otsu", "auto"):
        out = preprocess_image(img, mode=mode)
        assert out is not None and out.size > 0

    # Deskew should preserve shape on a rotated text image
    rot_mat = cv2.getRotationMatrix2D((250, 150), 8.0, 1.0)
    tilted = cv2.warpAffine(img, rot_mat, (500, 300), borderValue=(240, 240, 240))
    upright = deskew_image(tilted)
    assert upright.shape == tilted.shape


def test_text_cleaning_and_reading_order() -> None:
    assert clean_extracted_text("  Room   CS-204 | ~ ") == "Room CS-204"
    assert clean_extracted_text("Meeting at 10:30 , Hall B .") == "Meeting at 10:30, Hall B."
    assert clean_extracted_text("---|~") == ""

    regions = [
        OCRRegion("Department", 0.92, [[200, 20], [350, 20], [350, 50], [200, 50]], 200, 20, 350, 50),
        OCRRegion("Second Floor", 0.90, [[20, 90], [200, 90], [200, 120], [20, 120]], 20, 90, 200, 120),
        OCRRegion("Computer Science", 0.95, [[20, 18], [190, 18], [190, 52], [20, 52]], 20, 18, 190, 52),
    ]
    lines = combine_text_regions(regions)
    assert lines == ["Computer Science Department", "Second Floor"]
    assert format_for_voice(lines) == "Computer Science Department. Second Floor"

    wrapped = format_for_voice(["Assistive vision-", "ary technology helps", "visually impaired users."])
    assert wrapped == "Assistive visionary technology helps visually impaired users."


def test_process_ocr_results_filters_low_confidence() -> None:
    raw = [
        ([[10, 10], [200, 10], [200, 40], [10, 40]], "Computer Science", 0.95),
        ([[210, 10], [340, 10], [340, 40], [210, 40]], "Department", 0.93),
        ([[10, 60], [50, 60], [50, 80], [10, 80]], "noise", 0.12),
    ]
    processed = process_ocr_results(raw, min_confidence=0.25)
    assert processed["text"] == "Computer Science Department"
    assert 0.90 <= processed["confidence"] <= 1.0
    assert len(processed["regions"]) == 2


def test_end_to_end_signboard_and_document(sample_dir: Path, ocr_reader: TextReader) -> None:
    signboard_res = ocr_reader.read_text(sample_dir / "department_signboard.png")
    assert set(signboard_res.keys()) == {"text", "confidence"}
    assert "computer science department" in signboard_res["text"].lower()
    assert signboard_res["confidence"] >= 0.6

    classroom_res = ocr_reader.read_text(sample_dir / "classroom_board.png")
    assert "cs-204" in classroom_res["text"].lower() or "204" in classroom_res["text"].lower()

    doc_res = ocr_reader.read_text(sample_dir / "printed_document.png")
    assert "smart spectacles" in doc_res["text"].lower()
    assert doc_res["confidence"] >= 0.6


def test_multi_column_reading_order_and_large_board(sample_dir: Path, ocr_reader: TextReader) -> None:
    # Two clear vertical columns separated by a wide gutter should read column 1 then column 2
    col_regions = [
        OCRRegion("Left Top", 0.95, [[20, 20], [180, 20], [180, 50], [20, 50]], 20, 20, 180, 50),
        OCRRegion("Right Top", 0.94, [[360, 22], [520, 22], [520, 52], [360, 52]], 360, 22, 520, 52),
        OCRRegion("Left Bottom", 0.93, [[20, 90], [190, 90], [190, 120], [20, 120]], 20, 90, 190, 120),
        OCRRegion("Right Bottom", 0.91, [[360, 92], [530, 92], [530, 122], [360, 122]], 360, 92, 530, 122),
    ]
    lines = combine_text_regions(col_regions)
    assert lines == ["Left Top", "Left Bottom", "Right Top", "Right Bottom"]

    # Tiled large-board OCR should read the department signboard cleanly
    board_res = ocr_reader.read_large_board(sample_dir / "department_signboard.png", grid=(1, 2))
    assert "computer science" in board_res["text"].lower()
    assert board_res["confidence"] >= 0.6


def test_pdf_ocr(tmp_path: Path, ocr_reader: TextReader) -> None:
    pymupdf = pytest.importorskip("pymupdf")
    pdf_path = tmp_path / "sample_notice.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=300)
    page.insert_text((50, 120), "AI SMART SPECTACLES", fontsize=28)
    page.insert_text((50, 180), "ROOM CS-204 LAB", fontsize=24)
    doc.save(str(pdf_path))
    doc.close()

    res = ocr_reader.read_pdf(pdf_path, dpi=150)
    assert res["page_count"] == 1
    assert "smart spectacles" in res["text"].lower()
    assert res["confidence"] >= 0.5
