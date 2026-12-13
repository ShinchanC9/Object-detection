"""Unified sample generator, demonstrations (Deliverables 5 & 6), and evaluation (Deliverable 7)."""

from __future__ import annotations

import argparse
from difflib import SequenceMatcher
import json
from pathlib import Path
import re
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ocr.text_reader import TextReader, load_image, select_best_frame  # noqa: E402

SAMPLE_DIR = ROOT / "tests" / "sample_images"
REPORT_PATH = ROOT / "reports" / "ocr_testing_report.md"
OUT_DIR = ROOT / "reports" / "outputs"


def _font(names: list[str], size: int) -> ImageFont.ImageFont:
    for name in names:
        p = Path(r"C:\Windows\Fonts") / name
        if p.exists():
            try:
                return ImageFont.truetype(str(p), size=size)
            except OSError:
                pass
    return ImageFont.load_default()


def _save_card(path: Path, size: tuple[int, int], bg: tuple[int, int, int], lines: list[tuple[tuple[int, int], str, int, tuple[int, int, int]]], box_fill=None) -> None:
    img = Image.new("RGB", size, bg)
    draw = ImageDraw.Draw(img)
    if box_fill:
        draw.rectangle([30, 30, size[0] - 30, size[1] - 30], fill=box_fill, outline=(220, 225, 230), width=5)
    for (x, y), text, fsize, color in lines:
        draw.text((x, y), text, fill=color, font=_font(["arialbd.ttf", "arial.ttf", "Nirmala.ttc"], fsize))
    bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(path), bgr)


def generate_samples() -> list[dict[str, str]]:
    """Create sample test images for all 6 Task 5 categories, Task 6 Kannada, and Task 1 burst."""
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    specs = [
        ("classroom_board.png", "Classroom number boards", "ROOM CS-204. AI & ROBOTICS LAB", "en"),
        ("department_signboard.png", "Department signboards", "COMPUTER SCIENCE DEPARTMENT. SECOND FLOOR - BLOCK B", "en"),
        (
            "college_notice.png",
            "College notices",
            "COLLEGE NOTICE. Final Year Project Review is on 18 December at 10:30 AM in Seminar Hall.",
            "en",
        ),
        (
            "printed_document.png",
            "Printed documents",
            "Smart Spectacles User Guide. Press capture to read nearby signs and printed pages clearly.",
            "en",
        ),
        (
            "book_page.png",
            "Book pages",
            "Chapter 4: Assistive Vision. Optical character recognition converts printed signs into spoken guidance.",
            "en",
        ),
        ("road_direction_sign.png", "Road and direction signs", "CENTRAL LIBRARY 150m. MAIN GATE EXIT", "en"),
    ]

    _save_card(SAMPLE_DIR / "classroom_board.png", (860, 340), (235, 238, 240), [
        ((100, 85), "ROOM CS-204", 66, (255, 255, 255)),
        ((100, 195), "AI & ROBOTICS LAB", 40, (255, 220, 100)),
    ], box_fill=(22, 52, 92))

    _save_card(SAMPLE_DIR / "department_signboard.png", (1040, 320), (240, 242, 245), [
        ((75, 80), "COMPUTER SCIENCE DEPARTMENT", 50, (255, 255, 255)),
        ((75, 180), "SECOND FLOOR - BLOCK B", 34, (220, 245, 230)),
    ], box_fill=(18, 72, 54))

    _save_card(SAMPLE_DIR / "college_notice.png", (960, 440), (250, 249, 244), [
        ((310, 55), "COLLEGE NOTICE", 42, (20, 20, 20)),
        ((75, 150), "Final Year Project Review is on", 30, (25, 25, 25)),
        ((75, 215), "18 December at 10:30 AM in Seminar Hall.", 30, (25, 25, 25)),
    ])

    _save_card(SAMPLE_DIR / "printed_document.png", (980, 420), (252, 252, 250), [
        ((75, 65), "Smart Spectacles User Guide", 38, (15, 15, 15)),
        ((75, 155), "Press capture to read nearby signs", 30, (25, 25, 25)),
        ((75, 220), "and printed pages clearly.", 30, (25, 25, 25)),
    ])

    _save_card(SAMPLE_DIR / "book_page.png", (1020, 420), (244, 239, 226), [
        ((75, 65), "Chapter 4: Assistive Vision", 36, (30, 28, 25)),
        ((75, 155), "Optical character recognition converts", 28, (32, 30, 28)),
        ((75, 220), "printed signs into spoken guidance.", 28, (32, 30, 28)),
    ])

    _save_card(SAMPLE_DIR / "road_direction_sign.png", (920, 360), (210, 225, 235), [
        ((95, 95), "CENTRAL LIBRARY 150m", 54, (255, 255, 255)),
        ((95, 200), "MAIN GATE EXIT", 42, (255, 230, 80)),
    ], box_fill=(10, 96, 48))

    # Burst frames for Task 1 frame selection
    sharp = cv2.imread(str(SAMPLE_DIR / "department_signboard.png"))
    cv2.imwrite(str(SAMPLE_DIR / "burst_blurry.png"), cv2.GaussianBlur(sharp, (25, 25), 9.0))
    cv2.imwrite(str(SAMPLE_DIR / "burst_dark.png"), np.clip(sharp.astype(np.float32) * 0.08, 0, 255).astype(np.uint8))

    # Kannada sample for Task 6 if Windows Nirmala/Tunga font exists
    for fname in ("Nirmala.ttc", "Tunga.ttf"):
        p = Path(r"C:\Windows\Fonts") / fname
        if p.exists():
            img = Image.new("RGB", (820, 260), (248, 248, 248))
            draw = ImageDraw.Draw(img)
            draw.text((70, 90), "ಗಣಕಯಂತ್ರ ವಿಭಾಗ", fill=(15, 15, 15), font=ImageFont.truetype(str(p), size=54))
            cv2.imwrite(str(SAMPLE_DIR / "kannada_signboard.png"), cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR))
            specs.append(("kannada_signboard.png", "Multilingual (kn,en)", "ಗಣಕಯಂತ್ರ ವಿಭಾಗ", "kn"))
            break

    return [{"file": f, "category": c, "expected": e, "lang": l} for f, c, e, l in specs]


def _similarity(expected: str, predicted: str) -> tuple[float, float]:
    norm = lambda s: re.sub(r"\s+", " ", s.strip().lower())
    e, p = norm(expected), norm(predicted)
    char_acc = round(SequenceMatcher(None, e, p).ratio() * 100.0, 2)
    word_acc = round(SequenceMatcher(None, re.findall(r"\w+", e), re.findall(r"\w+", p)).ratio() * 100.0, 2)
    return char_acc, word_acc


def run_demo(kind: str, image_path: Path | None = None) -> None:
    """Run Signboard (Deliverable 5) or Printed Document (Deliverable 6) demonstration."""
    generate_samples()
    reader = TextReader()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if kind == "signboard":
        if image_path:
            frame = load_image(image_path)
            name = image_path.stem
        else:
            frames = [load_image(SAMPLE_DIR / n) for n in ("burst_blurry.png", "burst_dark.png", "department_signboard.png")]
            frame, q = select_best_frame(frames)
            print(f"[Signboard Demo] Selected sharpest frame: blur={q['blur']}, brightness={q['brightness']}, score={q['score']}")
            name = "department_signboard"
    else:
        path = image_path or (SAMPLE_DIR / "printed_document.png")
        frame = load_image(path)
        name = path.stem

    detailed = reader.read_text_detailed(frame)
    cv2.imwrite(str(OUT_DIR / f"{name}_annotated.png"), reader.draw_annotations(frame, detailed))
    print(json.dumps({"text": detailed["text"], "confidence": detailed["confidence"]}, indent=2, ensure_ascii=False))
    print(f"Mode={detailed['mode']}, Latency={detailed['latency_ms']} ms")


def run_eval() -> None:
    """Run Task 5 & 6 accuracy evaluation and write Deliverable 7 Markdown report."""
    specs = generate_samples()
    reader = TextReader()
    lines = [
        "# OCR Testing and Accuracy Report (Member 3)",
        "",
        "| Category | Mode | Char Acc (%) | Word Acc (%) | Confidence | Latency (ms) | Extracted Text |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for item in specs:
        if item["lang"] == "en":
            res = reader.read_text_detailed(SAMPLE_DIR / item["file"], preprocess_mode="auto")
        else:
            kn_reader = TextReader(languages=["kn", "en"])
            res = kn_reader.read_text_detailed(SAMPLE_DIR / item["file"], preprocess_mode="clahe")
        char_acc, word_acc = _similarity(item["expected"], res["text"])
        lines.append(
            f"| {item['category']} | `{res['mode']}` | {char_acc} | {word_acc} | "
            f"{res['confidence']} | {res['latency_ms']} | `{res['text']}` |"
        )

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote evaluation report to {REPORT_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SmartSpectacles Member 3 Demos & Evaluation")
    parser.add_argument("--mode", choices=["signboard", "document", "eval", "all"], default="all")
    parser.add_argument("--image", type=Path, default=None)
    args = parser.parse_args()

    if args.mode in ("signboard", "all"):
        run_demo("signboard", args.image)
    if args.mode in ("document", "all"):
        run_demo("document", args.image)
    if args.mode in ("eval", "all"):
        run_eval()
