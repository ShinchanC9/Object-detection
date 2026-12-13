"""Task 5 & 6 OCR Evaluation and Report Generator (Deliverable 7)."""

from __future__ import annotations

from difflib import SequenceMatcher
import json
from pathlib import Path
import re
import sys
from typing import Any

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import REPORTS_DIR, SAMPLE_IMAGES_DIR  # noqa: E402
from ocr.text_reader import TextReader, load_image  # noqa: E402
from tests.generate_samples import generate_all_samples  # noqa: E402


def _normalize_for_eval(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", text.strip().lower())
    return cleaned


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def compute_accuracy_metrics(expected: str, predicted: str) -> dict[str, float]:
    """Compute Character Accuracy (1 - CER), Word Accuracy, and Sequence Similarity."""
    exp_norm = _normalize_for_eval(expected)
    pred_norm = _normalize_for_eval(predicted)

    if not exp_norm:
        return {"char_accuracy": 1.0 if not pred_norm else 0.0, "word_accuracy": 1.0, "similarity": 1.0}

    char_dist = _levenshtein(exp_norm, pred_norm)
    char_acc = max(0.0, 1.0 - char_dist / max(1, len(exp_norm)))

    exp_words = re.findall(r"\w+", exp_norm)
    pred_words = re.findall(r"\w+", pred_norm)
    word_dist = _levenshtein(" ".join(exp_words), " ".join(pred_words)) if exp_words else 0
    # Word-level sequence similarity via SequenceMatcher on token lists
    word_sim = SequenceMatcher(None, exp_words, pred_words).ratio() if exp_words else 0.0
    char_sim = SequenceMatcher(None, exp_norm, pred_norm).ratio()

    return {
        "char_accuracy": round(char_acc * 100.0, 2),
        "word_accuracy": round(word_sim * 100.0, 2),
        "similarity": round(char_sim * 100.0, 2),
        "edit_distance": int(char_dist + 0 * word_dist),
    }


def evaluate_all() -> dict[str, Any]:
    """Run Task 1, Task 2/5 preprocessing benchmark, and Task 6 multilingual evaluation."""
    specs = generate_all_samples(SAMPLE_IMAGES_DIR)
    en_specs = [s for s in specs if s.language == "en"]
    multi_specs = [s for s in specs if s.language != "en"]

    reader_en = TextReader(languages=["en"])
    reader_en.load_model()

    # 1. Task 1 Frame Selection verification
    burst_paths = [
        SAMPLE_IMAGES_DIR / "burst_frame_blurry.png",
        SAMPLE_IMAGES_DIR / "burst_frame_dark.png",
        SAMPLE_IMAGES_DIR / "burst_frame_sharp.png",
    ]
    burst_frames = [load_image(p) for p in burst_paths]
    _, best_q = reader_en.select_suitable_frame(burst_frames)

    # 2. Task 5 Category Evaluation (auto mode) & Annotated Outputs
    out_dir = REPORTS_DIR / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    category_results: list[dict[str, Any]] = []
    for spec in en_specs:
        img_path = SAMPLE_IMAGES_DIR / spec.filename
        img = load_image(img_path)
        res = reader_en.read_text_detailed(img, preprocess_mode="auto")
        metrics = compute_accuracy_metrics(spec.expected_text, res["text"])

        annotated = reader_en.draw_annotations(img, res)
        cv2.imwrite(str(out_dir / f"{img_path.stem}_eval.png"), annotated)

        category_results.append(
            {
                "category": spec.category,
                "filename": spec.filename,
                "expected": spec.expected_text,
                "predicted": res["text"],
                "confidence": res["confidence"],
                "preprocess_mode": res["preprocess_mode"],
                "latency_ms": res["latency_ms"],
                **metrics,
            }
        )

    # 3. Task 2 Preprocessing Comparison across all 6 English samples
    modes_to_compare = ["raw", "grayscale", "clahe", "sharpen", "document", "adaptive_thresh", "otsu", "auto"]
    mode_summary: list[dict[str, Any]] = []
    for mode in modes_to_compare:
        char_accs, word_accs, confs, latencies = [], [], [], []
        for spec in en_specs:
            img = load_image(SAMPLE_IMAGES_DIR / spec.filename)
            res = reader_en.read_text_detailed(img, preprocess_mode=mode)
            m = compute_accuracy_metrics(spec.expected_text, res["text"])
            char_accs.append(m["char_accuracy"])
            word_accs.append(m["word_accuracy"])
            confs.append(res["confidence"])
            latencies.append(res["latency_ms"])
        mode_summary.append(
            {
                "mode": mode,
                "avg_char_accuracy": round(sum(char_accs) / len(char_accs), 2),
                "avg_word_accuracy": round(sum(word_accs) / len(word_accs), 2),
                "avg_confidence": round(sum(confs) / len(confs), 3),
                "avg_latency_ms": round(sum(latencies) / len(latencies), 1),
            }
        )

    # 4. Task 6 Language Support Evaluation (Kannada, Hindi)
    multilingual_results: list[dict[str, Any]] = []
    for spec in multi_specs:
        langs = [spec.language, "en"]
        entry: dict[str, Any] = {
            "language": spec.language,
            "languages_configured": langs,
            "filename": spec.filename,
            "expected": spec.expected_text,
        }
        try:
            multi_reader = TextReader(languages=langs)
            img = load_image(SAMPLE_IMAGES_DIR / spec.filename)
            res = multi_reader.read_text_detailed(img, preprocess_mode="clahe")
            metrics = compute_accuracy_metrics(spec.expected_text, res["text"])
            entry.update(
                {
                    "status": "ok",
                    "predicted": res["text"],
                    "confidence": res["confidence"],
                    "latency_ms": res["latency_ms"],
                    **metrics,
                }
            )
        except Exception as exc:  # pragma: no cover - defensive for offline/unsupported weights
            entry.update({"status": "error", "error": str(exc)})
        multilingual_results.append(entry)

    payload = {
        "device": reader_en.device,
        "frame_selection": best_q.__dict__,
        "category_results": category_results,
        "preprocessing_benchmark": mode_summary,
        "multilingual_results": multilingual_results,
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "evaluation_metrics.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    write_markdown_report(payload, REPORTS_DIR / "ocr_testing_report.md")
    return payload


def write_markdown_report(data: dict[str, Any], report_path: Path) -> None:
    """Write Deliverable 7: OCR Testing and Accuracy Report in Markdown."""
    lines = [
        "# OCR Testing and Accuracy Report (Member 3)",
        "",
        f"- **Execution Device**: `{data['device']}`",
        f"- **OCR Engine**: EasyOCR (`en`, `kn+en`, `hi+en`)",
        f"- **Frame Selection (Task 1)**: Selected sharp frame with blur variance `{data['frame_selection']['blur_score']}`, brightness `{data['frame_selection']['brightness']}`, overall score `{data['frame_selection']['overall_score']}` (`{data['frame_selection']['reason']}`).",
        "",
        "## 1. Scene & Document Category Results (Task 5, `auto` mode)",
        "",
        "| Category | Sample | Mode Chosen | Char Accuracy (%) | Word Accuracy (%) | Confidence | Latency (ms) |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for row in data["category_results"]:
        lines.append(
            f"| {row['category']} | `{row['filename']}` | `{row['preprocess_mode']}` | "
            f"{row['char_accuracy']} | {row['word_accuracy']} | {row['confidence']} | {row['latency_ms']} |"
        )

    lines.extend(
        [
            "",
            "### Extracted Text Comparison",
            "",
        ]
    )
    for row in data["category_results"]:
        lines.extend(
            [
                f"- **{row['category']}** (`{row['filename']}`):",
                f"  - Expected: `{row['expected']}`",
                f"  - Extracted: `{row['predicted']}`",
            ]
        )

    lines.extend(
        [
            "",
            "## 2. Preprocessing Pipeline Comparison (Task 2)",
            "",
            "| Preprocessing Mode | Avg Char Accuracy (%) | Avg Word Accuracy (%) | Avg Confidence | Avg Latency (ms) |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in data["preprocessing_benchmark"]:
        lines.append(
            f"| `{row['mode']}` | {row['avg_char_accuracy']} | {row['avg_word_accuracy']} | "
            f"{row['avg_confidence']} | {row['avg_latency_ms']} |"
        )

    lines.extend(
        [
            "",
            "## 3. Multilingual Support Evaluation (Task 6)",
            "",
        ]
    )
    if data["multilingual_results"]:
        lines.extend(
            [
                "| Language | Status | Expected | Extracted | Char Accuracy (%) | Confidence | Latency (ms) |",
                "|---|---|---|---|---:|---:|---:|",
            ]
        )
        for row in data["multilingual_results"]:
            if row.get("status") == "ok":
                lines.append(
                    f"| `{','.join(row['languages_configured'])}` | ok | `{row['expected']}` | "
                    f"`{row['predicted']}` | {row['char_accuracy']} | {row['confidence']} | {row['latency_ms']} |"
                )
            else:
                lines.append(
                    f"| `{','.join(row['languages_configured'])}` | error | `{row['expected']}` | "
                    f"{row.get('error', 'failed')} | - | - | - |"
                )
    else:
        lines.append("No multilingual fonts were available on the host to generate Indic test images.")

    lines.extend(
        [
            "",
            "## 4. Alternative OCR Models & Language Notes",
            "",
            "- **EasyOCR**: Out-of-the-box support for English (`en`), Kannada (`kn`, paired with `en`), Hindi/Devanagari (`hi`, paired with `en`), Tamil (`ta`), Telugu (`te`), and 80+ languages.",
            "- **PaddleOCR (Alternative)**: Well-suited as a drop-in fallback when higher printed-document throughput or specialized multilingual recognition (e.g., dense Kannada/Devanagari paragraphs) is needed.",
            "- **Voice Module Integration Contract (Deliverable 8)**: `TextReader.read_text(frame)` returns `{\"text\": str, \"confidence\": float}` directly matching Section 6 of the project specification.",
            "",
        ]
    )
    report_path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    results = evaluate_all()
    print(f"Saved evaluation report to {REPORTS_DIR / 'ocr_testing_report.md'}")
    print(f"Evaluated {len(results['category_results'])} Task 5 categories and {len(results['preprocessing_benchmark'])} preprocessing modes.")
