"""Deliverable 6: Printed Document Reading Demonstration (Member 3)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import REPORTS_DIR, SAMPLE_IMAGES_DIR  # noqa: E402
from ocr.text_reader import TextReader, load_image  # noqa: E402
from tests.generate_samples import generate_all_samples  # noqa: E402


def run_document_demo(image_path: Path | None = None, preprocess_mode: str = "auto") -> dict:
    """Demonstrate document preprocessing, line ordering, text cleaning, and voice output."""
    if image_path is None:
        generate_all_samples()
        image_path = SAMPLE_IMAGES_DIR / "printed_document.png"

    image = load_image(image_path)
    reader = TextReader(languages=["en"])
    detailed = reader.read_text_detailed(image, preprocess_mode=preprocess_mode)
    voice_payload = {
        "text": detailed["text"],
        "confidence": detailed["confidence"],
    }

    out_dir = REPORTS_DIR / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    annotated = reader.draw_annotations(image, detailed)
    annotated_path = out_dir / f"{image_path.stem}_annotated.png"
    cv2.imwrite(str(annotated_path), annotated)

    print("[Task 4] Ordered Lines:")
    for idx, line in enumerate(detailed["lines"], start=1):
        print(f"  {idx}. {line}")

    print("\n[Deliverable 8] Voice-Module JSON Output:")
    print(json.dumps(voice_payload, indent=2, ensure_ascii=False))
    print(
        f"\nDiagnostics -> mode={detailed['preprocess_mode']}, "
        f"regions={len(detailed['regions'])}, latency={detailed['latency_ms']} ms"
    )
    print(f"Annotated image saved to: {annotated_path}")
    return detailed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SmartSpectacles Printed Document OCR Demo")
    parser.add_argument("--image", type=Path, default=None, help="Optional document image path")
    parser.add_argument(
        "--mode",
        type=str,
        default="auto",
        help="Preprocessing mode (auto, clahe, document, sharpen, adaptive_thresh, otsu, raw)",
    )
    args = parser.parse_args()
    run_document_demo(args.image, preprocess_mode=args.mode)
