"""Deliverable 5: Signboard Recognition Demonstration (Member 3)."""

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


def run_signboard_demo(image_path: Path | None = None) -> dict:
    """Demonstrate frame selection, signboard preprocessing, EasyOCR, and voice JSON output."""
    if image_path is None:
        generate_all_samples()
        burst_paths = [
            SAMPLE_IMAGES_DIR / "burst_frame_blurry.png",
            SAMPLE_IMAGES_DIR / "burst_frame_dark.png",
            SAMPLE_IMAGES_DIR / "burst_frame_sharp.png",
        ]
        frames = [load_image(p) for p in burst_paths]
        reader = TextReader(languages=["en"])
        best_frame, quality = reader.select_suitable_frame(frames)
        print(
            f"[Task 1] Selected best frame from burst of {len(frames)} frames: "
            f"blur={quality.blur_score}, brightness={quality.brightness}, "
            f"score={quality.overall_score} ({quality.reason})"
        )
        target_image = best_frame
        stem = "department_signboard"
    else:
        reader = TextReader(languages=["en"])
        target_image = load_image(image_path)
        stem = image_path.stem

    detailed = reader.read_text_detailed(target_image, preprocess_mode="auto")
    voice_payload = {
        "text": detailed["text"],
        "confidence": detailed["confidence"],
    }

    out_dir = REPORTS_DIR / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    annotated = reader.draw_annotations(target_image, detailed)
    annotated_path = out_dir / f"{stem}_annotated.png"
    cv2.imwrite(str(annotated_path), annotated)

    print("\n[Task 3 & 4] Voice-Module JSON Output:")
    print(json.dumps(voice_payload, indent=2, ensure_ascii=False))
    print(
        f"\nDiagnostics -> mode={detailed['preprocess_mode']}, "
        f"regions={len(detailed['regions'])}, latency={detailed['latency_ms']} ms"
    )
    print(f"Annotated image saved to: {annotated_path}")
    return detailed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SmartSpectacles Signboard OCR Demo")
    parser.add_argument("--image", type=Path, default=None, help="Optional signboard image path")
    args = parser.parse_args()
    run_signboard_demo(args.image)
