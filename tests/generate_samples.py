"""Generate realistic test images for all Task 5 OCR categories and Task 6 languages."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from config import SAMPLE_IMAGES_DIR


@dataclass(frozen=True)
class SampleSpec:
    """Ground-truth metadata for a generated test image."""

    filename: str
    category: str
    expected_text: str
    language: str = "en"


def _find_font(candidates: list[str], size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    fonts_dir = Path(r"C:\Windows\Fonts")
    for name in candidates:
        path = fonts_dir / name
        if path.exists():
            try:
                return ImageFont.truetype(str(path), size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _pil_to_bgr(img: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR)


def _add_uneven_lighting_and_noise(
    bgr: np.ndarray,
    noise_sigma: float = 5.0,
    shadow_strength: float = 0.22,
) -> np.ndarray:
    h, w = bgr.shape[:2]
    x_grad = np.linspace(1.0, 1.0 - shadow_strength, w, dtype=np.float32)
    y_grad = np.linspace(1.0, 1.0 - shadow_strength * 0.6, h, dtype=np.float32)
    mask = np.outer(y_grad, x_grad)[:, :, None]
    lit = np.clip(bgr.astype(np.float32) * mask, 0, 255)
    rng = np.random.default_rng(42)
    noisy = lit + rng.normal(0.0, noise_sigma, size=lit.shape).astype(np.float32)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def _create_classroom_board(out_dir: Path) -> SampleSpec:
    img = Image.new("RGB", (900, 420), (235, 238, 240))
    draw = ImageDraw.Draw(img)
    draw.rectangle([40, 40, 860, 380], fill=(22, 52, 92), outline=(200, 205, 210), width=6)
    f_big = _find_font(["arialbd.ttf", "calibrib.ttf", "segoeui.ttf"], 72)
    f_sub = _find_font(["arial.ttf", "calibri.ttf"], 42)
    draw.text((150, 105), "ROOM CS-204", fill=(255, 255, 255), font=f_big)
    draw.text((150, 225), "AI & ROBOTICS LAB", fill=(255, 220, 100), font=f_sub)

    bgr = _add_uneven_lighting_and_noise(_pil_to_bgr(img), noise_sigma=4.0, shadow_strength=0.15)
    cv2.imwrite(str(out_dir / "classroom_board.png"), bgr)
    return SampleSpec(
        filename="classroom_board.png",
        category="Classroom number boards",
        expected_text="ROOM CS-204. AI & ROBOTICS LAB",
    )


def _create_department_signboard(out_dir: Path) -> SampleSpec:
    img = Image.new("RGB", (1100, 360), (240, 242, 245))
    draw = ImageDraw.Draw(img)
    draw.rectangle([30, 35, 1070, 325], fill=(18, 72, 54), outline=(230, 230, 230), width=5)
    f_title = _find_font(["arialbd.ttf", "calibrib.ttf"], 54)
    f_sub = _find_font(["arial.ttf", "calibri.ttf"], 34)
    draw.text((90, 95), "COMPUTER SCIENCE DEPARTMENT", fill=(255, 255, 255), font=f_title)
    draw.text((90, 200), "SECOND FLOOR - BLOCK B", fill=(220, 245, 230), font=f_sub)

    bgr = _add_uneven_lighting_and_noise(_pil_to_bgr(img), noise_sigma=4.0, shadow_strength=0.12)
    cv2.imwrite(str(out_dir / "department_signboard.png"), bgr)
    return SampleSpec(
        filename="department_signboard.png",
        category="Department signboards",
        expected_text="COMPUTER SCIENCE DEPARTMENT. SECOND FLOOR - BLOCK B",
    )


def _create_college_notice(out_dir: Path) -> SampleSpec:
    img = Image.new("RGB", (980, 720), (250, 249, 244))
    draw = ImageDraw.Draw(img)
    draw.rectangle([30, 30, 950, 690], outline=(60, 60, 60), width=3)
    f_head = _find_font(["arialbd.ttf", "timesbd.ttf"], 44)
    f_body = _find_font(["arial.ttf", "times.ttf"], 30)
    draw.text((290, 70), "COLLEGE NOTICE", fill=(20, 20, 20), font=f_head)
    draw.line([(90, 140), (890, 140)], fill=(40, 40, 40), width=3)
    lines = [
        "Final Year Project Review is scheduled",
        "on 18 December at 10:30 AM in Seminar Hall.",
        "All team members must bring their modules",
        "and printed project reports.",
    ]
    y = 190
    for line in lines:
        draw.text((90, y), line, fill=(25, 25, 25), font=f_body)
        y += 85

    bgr = _add_uneven_lighting_and_noise(_pil_to_bgr(img), noise_sigma=4.0, shadow_strength=0.18)
    cv2.imwrite(str(out_dir / "college_notice.png"), bgr)
    return SampleSpec(
        filename="college_notice.png",
        category="College notices",
        expected_text=(
            "COLLEGE NOTICE. Final Year Project Review is scheduled on "
            "18 December at 10:30 AM in Seminar Hall. "
            "All team members must bring their modules and printed project reports."
        ),
    )


def _create_printed_document(out_dir: Path) -> SampleSpec:
    img = Image.new("RGB", (1050, 760), (252, 252, 250))
    draw = ImageDraw.Draw(img)
    f_head = _find_font(["timesbd.ttf", "arialbd.ttf"], 38)
    f_body = _find_font(["times.ttf", "arial.ttf"], 29)
    draw.text((80, 70), "Smart Spectacles User Guide", fill=(15, 15, 15), font=f_head)
    lines = [
        "Press the capture button on the frame to read",
        "nearby signs, room numbers, and printed pages.",
        "Keep the camera steady for two seconds while",
        "the system extracts text and speaks clearly.",
    ]
    y = 165
    for line in lines:
        draw.text((80, y), line, fill=(20, 20, 20), font=f_body)
        y += 78

    bgr = _add_uneven_lighting_and_noise(_pil_to_bgr(img), noise_sigma=5.0, shadow_strength=0.25)
    cv2.imwrite(str(out_dir / "printed_document.png"), bgr)
    return SampleSpec(
        filename="printed_document.png",
        category="Printed documents",
        expected_text=(
            "Smart Spectacles User Guide. Press the capture button on the frame to read "
            "nearby signs, room numbers, and printed pages. Keep the camera steady for two seconds while "
            "the system extracts text and speaks clearly."
        ),
    )


def _create_book_page(out_dir: Path) -> SampleSpec:
    img = Image.new("RGB", (1000, 780), (244, 239, 226))
    draw = ImageDraw.Draw(img)
    f_chap = _find_font(["timesbd.ttf", "georgia.ttf", "arialbd.ttf"], 36)
    f_body = _find_font(["times.ttf", "georgia.ttf", "arial.ttf"], 28)
    draw.text((90, 75), "Chapter 4: Assistive Vision Systems", fill=(30, 28, 25), font=f_chap)
    lines = [
        "Assistive technology helps visually impaired",
        "people navigate unfamiliar indoor spaces safely.",
        "Optical character recognition converts printed",
        "signs and labels into clear spoken guidance.",
    ]
    y = 175
    for line in lines:
        draw.text((90, y), line, fill=(32, 30, 28), font=f_body)
        y += 76

    bgr = _add_uneven_lighting_and_noise(_pil_to_bgr(img), noise_sigma=5.0, shadow_strength=0.20)
    cv2.imwrite(str(out_dir / "book_page.png"), bgr)
    return SampleSpec(
        filename="book_page.png",
        category="Book pages",
        expected_text=(
            "Chapter 4: Assistive Vision Systems. Assistive technology helps visually impaired "
            "people navigate unfamiliar indoor spaces safely. Optical character recognition converts printed "
            "signs and labels into clear spoken guidance."
        ),
    )


def _create_road_direction_sign(out_dir: Path) -> SampleSpec:
    img = Image.new("RGB", (980, 460), (210, 225, 235))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle([50, 50, 930, 410], radius=24, fill=(10, 96, 48), outline=(255, 255, 255), width=7)
    f_big = _find_font(["arialbd.ttf", "calibrib.ttf"], 58)
    f_sub = _find_font(["arialbd.ttf", "arial.ttf"], 46)
    draw.text((120, 115), "CENTRAL LIBRARY 150m", fill=(255, 255, 255), font=f_big)
    draw.text((120, 240), "MAIN GATE EXIT", fill=(255, 230, 80), font=f_sub)

    bgr = _add_uneven_lighting_and_noise(_pil_to_bgr(img), noise_sigma=5.0, shadow_strength=0.14)
    cv2.imwrite(str(out_dir / "road_direction_sign.png"), bgr)
    return SampleSpec(
        filename="road_direction_sign.png",
        category="Road and direction signs",
        expected_text="CENTRAL LIBRARY 150m. MAIN GATE EXIT",
    )


def _create_multilingual_sample(out_dir: Path, filename: str, text: str, language: str) -> Optional[SampleSpec]:
    fonts_dir = Path(r"C:\Windows\Fonts")
    font_path = None
    for candidate in ("Nirmala.ttc", "NirmalaB.ttf", "Tunga.ttf", "mangal.ttf"):
        p = fonts_dir / candidate
        if p.exists():
            font_path = p
            break
    if font_path is None:
        return None

    img = Image.new("RGB", (920, 300), (248, 248, 248))
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype(str(font_path), size=56)
    draw.rectangle([25, 25, 895, 275], outline=(30, 60, 120), width=4)
    draw.text((80, 105), text, fill=(15, 15, 15), font=font)
    cv2.imwrite(str(out_dir / filename), _pil_to_bgr(img))
    return SampleSpec(
        filename=filename,
        category=f"Multilingual ({language})",
        expected_text=text,
        language=language,
    )


def _create_burst_frames(out_dir: Path) -> None:
    """Create sharp, blurry, and dark candidate frames for Task 1 frame selection."""
    base = cv2.imread(str(out_dir / "department_signboard.png"))
    blurry = cv2.GaussianBlur(base, (25, 25), 9.0)
    dark = np.clip(base.astype(np.float32) * 0.08, 0, 255).astype(np.uint8)
    cv2.imwrite(str(out_dir / "burst_frame_blurry.png"), blurry)
    cv2.imwrite(str(out_dir / "burst_frame_dark.png"), dark)
    cv2.imwrite(str(out_dir / "burst_frame_sharp.png"), base)


def generate_all_samples(out_dir: Path = SAMPLE_IMAGES_DIR) -> list[SampleSpec]:
    """Generate all sample test images and write a ground_truth.json manifest."""
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        _create_classroom_board(out_dir),
        _create_department_signboard(out_dir),
        _create_college_notice(out_dir),
        _create_printed_document(out_dir),
        _create_book_page(out_dir),
        _create_road_direction_sign(out_dir),
    ]

    kn_spec = _create_multilingual_sample(
        out_dir,
        filename="kannada_signboard.png",
        text="ಗಣಕಯಂತ್ರ ವಿಭಾಗ",
        language="kn",
    )
    if kn_spec is not None:
        specs.append(kn_spec)

    hi_spec = _create_multilingual_sample(
        out_dir,
        filename="hindi_signboard.png",
        text="पुस्तकालय कक्ष 102",
        language="hi",
    )
    if hi_spec is not None:
        specs.append(hi_spec)

    _create_burst_frames(out_dir)

    manifest_path = out_dir / "ground_truth.json"
    manifest_path.write_text(
        json.dumps([s.__dict__ for s in specs], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return specs


if __name__ == "__main__":
    generated = generate_all_samples()
    print(f"Generated {len(generated)} test samples in {SAMPLE_IMAGES_DIR}")
