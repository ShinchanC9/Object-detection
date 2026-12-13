"""Unit and integration tests for Member 3 OCR & Text Recognition module."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ocr.text_reader import (  # noqa: E402
    TextReader,
    clean_text,
    format_for_voice,
    group_reading_order,
    preprocess_image,
    process_detections,
    score_frame_quality,
    select_best_frame,
)
from tests.run_demos import SAMPLE_DIR, generate_samples  # noqa: E402


class TestMember3OCR(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        generate_samples()
        cls.reader = TextReader(languages=["en"])
        cls.reader.load_model()

    def test_frame_quality_and_selection(self) -> None:
        blurry = cv2.imread(str(SAMPLE_DIR / "burst_blurry.png"))
        dark = cv2.imread(str(SAMPLE_DIR / "burst_dark.png"))
        sharp = cv2.imread(str(SAMPLE_DIR / "department_signboard.png"))

        self.assertFalse(score_frame_quality(blurry)["suitable"])
        self.assertFalse(score_frame_quality(dark)["suitable"])
        self.assertTrue(score_frame_quality(sharp)["suitable"])

        best, quality = select_best_frame([blurry, dark, sharp])
        self.assertTrue(quality["suitable"])
        self.assertEqual(best.shape, sharp.shape)

    def test_preprocessing_modes(self) -> None:
        img = np.full((300, 500, 3), 240, dtype=np.uint8)
        cv2.putText(img, "ROOM 101", (40, 170), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (20, 20, 20), 4)
        for mode in ("raw", "grayscale", "clahe", "sharpen", "adaptive", "otsu"):
            out = preprocess_image(img, mode=mode)
            self.assertGreater(out.size, 0)

    def test_text_cleaning_and_voice_formatting(self) -> None:
        self.assertEqual(clean_text("  Room   CS-204 | ~ "), "Room CS-204")
        self.assertEqual(clean_text("Meeting at 10:30 , Hall B ."), "Meeting at 10:30, Hall B.")
        self.assertEqual(clean_text("---|~"), "")

        regions = [
            {"text": "Department", "x1": 200, "yc": 35.0, "h": 30},
            {"text": "Second Floor", "x1": 20, "yc": 105.0, "h": 30},
            {"text": "Computer Science", "x1": 20, "yc": 35.0, "h": 30},
        ]
        lines = group_reading_order(regions)
        self.assertEqual(lines, ["Computer Science Department", "Second Floor"])
        self.assertEqual(format_for_voice(lines), "Computer Science Department. Second Floor")

    def test_confidence_filtering(self) -> None:
        raw = [
            ([[10, 10], [200, 10], [200, 40], [10, 40]], "Computer Science", 0.95),
            ([[210, 10], [340, 10], [340, 40], [210, 40]], "Department", 0.93),
            ([[10, 60], [50, 60], [50, 80], [10, 80]], "noise", 0.12),
        ]
        res = process_detections(raw, min_confidence=0.25)
        self.assertEqual(res["text"], "Computer Science Department")
        self.assertEqual(len(res["regions"]), 2)

    def test_end_to_end_ocr_contract(self) -> None:
        sign = self.reader.read_text(SAMPLE_DIR / "department_signboard.png")
        self.assertEqual(set(sign.keys()), {"text", "confidence"})
        self.assertIn("computer science department", sign["text"].lower())
        self.assertGreaterEqual(sign["confidence"], 0.6)

        doc = self.reader.read_text(SAMPLE_DIR / "printed_document.png")
        self.assertIn("smart spectacles", doc["text"].lower())


if __name__ == "__main__":
    unittest.main(verbosity=2)
