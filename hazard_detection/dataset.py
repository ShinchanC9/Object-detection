"""Download openly licensed hazard datasets and build one unified YOLO dataset.

Sources (no account or API key needed; licenses recorded in ``SOURCES``):

* ROD-Dataset (Hugging Face, MIT)          -> ``stairs``, ``pole``
* RDD2022 4-class export (Hugging Face, CC BY-SA 4.0) -> ``pothole``
* Open Images V7 boxes (Google, CC BY 4.0 annotations / CC BY 2.0 images)
                                           -> ``stairs``, ``door``

Downloaded files are treated as untrusted data: only CSV/Parquet/JSON are parsed
and images are decoded with OpenCV; nothing from a dataset is ever executed.

Usage (from the repository root)::

    .venv\\Scripts\\python -m hazard_detection.dataset              # download + build
    .venv\\Scripts\\python -m hazard_detection.dataset --build-only # rebuild from cache

Re-running is safe: cached images are skipped and the output is rebuilt
deterministically from the cache.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import shutil
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional
from urllib.parse import quote

import numpy as np

from hazard_detection.classes import CLASS_NAMES

PACKAGE_DIR = Path(__file__).resolve().parent
DATA_DIR = PACKAGE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
CACHE_DIR = DATA_DIR / "cache"
OUT_DIR = DATA_DIR / "hazards"
SUMMARY_PATH = PACKAGE_DIR / "reports" / "dataset_summary.json"

MAX_SIDE = 640          # cached images are downscaled to this longest side
MIN_BOX = 0.002         # drop boxes thinner than this (normalized)
MAX_DOWNLOAD_BYTES = 40 * 1024 * 1024
CLASS_ID = {name: i for i, name in enumerate(CLASS_NAMES)}

ROD_REPO = "ashirkhurram07/Obstacle-Detection-Dataset-YOLO"
ROD_REV = "05e2d6f91dccad03935ebb172cd0f5ed84131a6b"
RDD_REPO = "dronefreak/RDD2022"
RDD_REV = "992911b855dc45b5be66a6efcd11b9a04f660ed0"
OI_IMAGE_URL = "https://open-images-dataset.s3.amazonaws.com/{folder}/{image_id}.jpg"
OI_CSVS = {  # Open Images split -> (bbox CSV URL, our split)
    "validation": ("https://storage.googleapis.com/openimages/v5/validation-annotations-bbox.csv", "val"),
    "test": ("https://storage.googleapis.com/openimages/v5/test-annotations-bbox.csv", "val"),
    "train": ("https://storage.googleapis.com/openimages/v6/oidv6-train-annotations-bbox.csv", "train"),
}

ROD_CLASS_MAP = {4: "stairs", 6: "pole"}                  # ROD ids: 4 Stairs, 6 Electrical Pole
RDD_CLASS_MAP = {"pothole": "pothole"}                    # RDD2022 D40
OI_CLASS_MAP = {"/m/01lynh": "stairs", "/m/02dgv": "door"}

# Max images containing each class per split (keeps the set within ~10k images).
CAPS: dict[tuple[str, str], int] = {
    ("stairs", "train"): 2400, ("stairs", "val"): 500,
    ("pothole", "train"): 2200, ("pothole", "val"): 450,
    ("door", "train"): 2400, ("door", "val"): 500,
    ("pole", "train"): 2000, ("pole", "val"): 400,
}

SOURCES = {
    "rod": {
        "name": "ROD-Dataset: Real-Time Obstacle Detection (YOLO)",
        "url": f"https://huggingface.co/datasets/{ROD_REPO}",
        "revision": ROD_REV,
        "license": "MIT (dataset card); the aggregated Roboflow Universe sources keep their original licenses",
        "classes": {"Stairs": "stairs", "Electrical Pole": "pole"},
    },
    "rdd2022": {
        "name": "RDD2022 road damage, 4-class YOLO export (D40 pothole only)",
        "url": f"https://huggingface.co/datasets/{RDD_REPO}",
        "revision": RDD_REV,
        "license": "CC BY-SA 4.0 (original: https://doi.org/10.6084/m9.figshare.21431547)",
        "classes": {"pothole (D40)": "pothole"},
    },
    "openimages": {
        "name": "Open Images V7 bounding boxes",
        "url": "https://storage.googleapis.com/openimages/web/index.html",
        "revision": "v5 validation/test + v6 train bbox CSVs",
        "license": "Annotations CC BY 4.0; images listed by Google as CC BY 2.0",
        "classes": {"Stairs (/m/01lynh)": "stairs", "Door (/m/02dgv)": "door"},
    },
}

Box = tuple[int, float, float, float, float]  # class id, cx, cy, w, h (normalized)


@dataclass
class Record:
    """One source image and its hazard boxes."""

    source: str
    key: str
    url: str
    split: str  # "train" | "val"
    boxes: list = field(default_factory=list)  # list[Box]; pixel xywh if pixel_xywh
    pixel_xywh: bool = False

    @property
    def uid(self) -> str:
        return f"{self.source}_{self.key}"

    def class_ids(self) -> set[int]:
        return {int(b[0]) for b in self.boxes}


# ----------------------------------------------------------------------------- pure helpers
def clip_yolo(cls: int, cx: float, cy: float, w: float, h: float) -> Optional[Box]:
    """Clip a normalized YOLO box to the image; ``None`` if it degenerates."""
    x1, y1 = max(0.0, cx - w / 2), max(0.0, cy - h / 2)
    x2, y2 = min(1.0, cx + w / 2), min(1.0, cy + h / 2)
    if x2 - x1 < MIN_BOX or y2 - y1 < MIN_BOX:
        return None
    return (int(cls), (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1)


def coco_to_yolo(cls: int, x: float, y: float, w: float, h: float, img_w: int, img_h: int) -> Optional[Box]:
    """Pixel top-left ``xywh`` (COCO) -> normalized YOLO box."""
    if img_w <= 0 or img_h <= 0:
        return None
    return clip_yolo(cls, (x + w / 2) / img_w, (y + h / 2) / img_h, w / img_w, h / img_h)


def corners_to_yolo(cls: int, xmin: float, xmax: float, ymin: float, ymax: float) -> Optional[Box]:
    """Normalized corners (Open Images ``XMin,XMax,YMin,YMax``) -> YOLO box."""
    return clip_yolo(cls, (xmin + xmax) / 2, (ymin + ymax) / 2, xmax - xmin, ymax - ymin)


def remap_rod_boxes(bboxes_json: str, class_map: dict[int, str] = ROD_CLASS_MAP) -> list[Box]:
    """Parse ROD ``bboxes_yolo`` JSON and keep only mapped hazard classes."""
    out: list[Box] = []
    for item in json.loads(bboxes_json or "[]"):
        name = class_map.get(int(item["class_id"]))
        if name is None:
            continue
        # Part of ROD (e.g. the IMG_14xxx block) has "Electrical Pole" boxes drawn over road
        # dividers/kerbs; a real pole is taller than wide, so wide pole boxes are dropped.
        if name == "pole" and float(item["width"]) > float(item["height"]):
            continue
        box = clip_yolo(CLASS_ID[name], float(item["x_center"]), float(item["y_center"]),
                        float(item["width"]), float(item["height"]))
        if box:
            out.append(box)
    return out


def format_label(boxes: Iterable[Box]) -> str:
    """YOLO txt content for a list of boxes."""
    return "".join(f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n" for c, cx, cy, w, h in boxes)


def parse_label(text: str) -> list[Box]:
    boxes: list[Box] = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 5:
            boxes.append((int(parts[0]), *map(float, parts[1:])))
    return boxes


def stable_rank(key: str) -> str:
    return hashlib.sha1(key.encode("utf-8")).hexdigest()


def select_capped(records: list[Record], caps: dict[tuple[str, str], int] = CAPS) -> list[Record]:
    """Deterministically sample records so each (class, split) stays under its cap.

    Classes are filled in ``CLASS_NAMES`` order; an image already selected for one
    class also counts toward every other class it contains.
    """
    ordered = sorted(records, key=lambda r: stable_rank(r.uid))
    chosen: dict[str, Record] = {}
    counts: dict[tuple[int, str], int] = defaultdict(int)
    for name in CLASS_NAMES:
        cid = CLASS_ID[name]
        for rec in ordered:
            if rec.uid in chosen or cid not in rec.class_ids():
                continue
            if counts[(cid, rec.split)] >= caps.get((name, rec.split), 0):
                continue
            chosen[rec.uid] = rec
            for c in rec.class_ids():
                counts[(c, rec.split)] += 1
    return sorted(chosen.values(), key=lambda r: r.uid)


def dhash(gray: np.ndarray) -> int:
    """64-bit difference hash of a grayscale image."""
    import cv2

    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def dedupe_hash(img_bgr: np.ndarray) -> int:
    """Flip-invariant near-duplicate key (Roboflow exports often contain flipped copies)."""
    import cv2

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    return min(dhash(gray), dhash(gray[:, ::-1]))


def resolve_duplicates(items: list[tuple[str, str, int]]) -> set[str]:
    """Keep one image per hash; if a duplicate group touches val, keep a val copy only."""
    groups: dict[int, list[tuple[str, str]]] = defaultdict(list)
    for uid, split, h in items:
        groups[h].append((uid, split))
    keep: set[str] = set()
    for members in groups.values():
        members.sort(key=lambda m: (m[1] != "val", m[0]))
        keep.add(members[0][0])
    return keep


def class_balance(entries: Iterable[tuple[str, list[Box]]]) -> dict:
    """Per split and class: number of images and boxes."""
    report: dict = {}
    for split, boxes in entries:
        sp = report.setdefault(split, {"images": 0, "classes": {n: {"images": 0, "boxes": 0} for n in CLASS_NAMES}})
        sp["images"] += 1
        for cid in {b[0] for b in boxes}:
            sp["classes"][CLASS_NAMES[cid]]["images"] += 1
        for b in boxes:
            sp["classes"][CLASS_NAMES[b[0]]]["boxes"] += 1
    return report


def write_data_yaml(out_dir: Path) -> Path:
    path = out_dir / "data.yaml"
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(CLASS_NAMES))
    path.write_text(f"path: {out_dir.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n{names}\n",
                    encoding="utf-8")
    return path


# ----------------------------------------------------------------------------- network I/O
def _session():
    import requests

    s = requests.Session()
    s.headers["User-Agent"] = "hazard-dataset-builder/1.0"
    return s


def http_get(session, url: str, max_bytes: int = MAX_DOWNLOAD_BYTES, retries: int = 6) -> bytes:
    """GET with retry/backoff on 429/5xx and a hard size limit."""
    delay = 2.0
    for attempt in range(retries):
        try:
            with session.get(url, stream=True, timeout=60) as r:
                if r.status_code == 429 or r.status_code >= 500:
                    wait = float(r.headers.get("Retry-After", delay))
                    time.sleep(min(wait, 90.0))
                    delay *= 2
                    continue
                r.raise_for_status()
                buf = io.BytesIO()
                for chunk in r.iter_content(1 << 16):
                    buf.write(chunk)
                    if buf.tell() > max_bytes:
                        raise ValueError(f"download larger than {max_bytes} bytes: {url}")
                return buf.getvalue()
        except (OSError, ConnectionError):  # requests exceptions subclass OSError
            if attempt == retries - 1:
                raise
            time.sleep(delay)
            delay *= 2
    raise RuntimeError(f"giving up after {retries} attempts: {url}")


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _cached_get(session, url: str, path: Path, max_bytes: int = 200 * 1024 * 1024) -> Path:
    if not path.exists():
        _atomic_write(path, http_get(session, url, max_bytes=max_bytes))
    return path


def hf_url(repo: str, rev: str, path: str) -> str:
    return f"https://huggingface.co/datasets/{repo}/resolve/{quote(rev, safe='')}/{quote(path)}"


def rod_records(session) -> list[Record]:
    import pandas as pd

    records: list[Record] = []
    for src_split, split in (("train", "train"), ("valid", "val"), ("test", "val")):
        meta = _cached_get(session, hf_url(ROD_REPO, ROD_REV, f"{src_split}/metadata.csv"),
                           RAW_DIR / "rod" / f"{src_split}_metadata.csv")
        df = pd.read_csv(meta)
        for row in df.itertuples(index=False):
            boxes = remap_rod_boxes(row.bboxes_yolo if isinstance(row.bboxes_yolo, str) else "[]")
            if not boxes:
                continue
            rel = f"{src_split}/{row.file_name}"
            records.append(Record("rod", Path(row.file_name).stem, hf_url(ROD_REPO, ROD_REV, rel), split, boxes))
    return records


def rdd_records(session) -> list[Record]:
    import pandas as pd

    records: list[Record] = []
    for src_split, split in (("train", "train"), ("validation", "val"), ("test", "val")):
        meta = _cached_get(session, hf_url(RDD_REPO, "refs/convert/parquet", f"default/{src_split}/0000.parquet"),
                           RAW_DIR / "rdd2022" / f"{src_split}.parquet")
        df = pd.read_parquet(meta)
        for row in df.itertuples(index=False):
            cats = list(row.objects["category"])
            boxes = [(CLASS_ID[RDD_CLASS_MAP[c]], *map(float, bb))
                     for c, bb in zip(cats, row.objects["bbox"]) if c in RDD_CLASS_MAP]
            if not boxes:
                continue
            rel = row.image["path"].split("@", 1)[1].split("/", 1)[1]  # strip "hf://...@<sha>/"
            if Path(rel).stem.startswith("China_Drone"):  # aerial view: wrong domain for a wearable camera
                continue
            records.append(Record("rdd2022", Path(rel).stem, hf_url(RDD_REPO, RDD_REV, rel), split, boxes,
                                  pixel_xywh=True))
    return records


def _filter_oi_csv(session, url: str, dest: Path, labels: set[str]) -> Path:
    """Stream a (possibly 2 GB) Open Images CSV and keep only rows of ``labels``."""
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    kept = 0
    with session.get(url, stream=True, timeout=120) as r, tmp.open("w", encoding="utf-8", newline="") as out:
        r.raise_for_status()
        lines = r.iter_lines(decode_unicode=True)
        out.write(next(lines) + "\n")
        for line in lines:
            if line and line.split(",", 3)[2] in labels:
                out.write(line + "\n")
                kept += 1
    os.replace(tmp, dest)
    print(f"[openimages] {dest.name}: kept {kept} rows")
    return dest


def openimages_records(session, use_train: bool = True) -> list[Record]:
    records: list[Record] = []
    for folder, (url, split) in OI_CSVS.items():
        if folder == "train" and not use_train:
            continue
        csv_path = _filter_oi_csv(session, url, RAW_DIR / "openimages" / f"{folder}-hazards.csv", set(OI_CLASS_MAP))
        per_image: dict[str, list[Box]] = defaultdict(list)
        depiction: set[str] = set()
        with csv_path.open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if row["IsDepiction"] == "1":  # drawings/photos-of-photos: skip the image
                    depiction.add(row["ImageID"])
                    continue
                box = corners_to_yolo(CLASS_ID[OI_CLASS_MAP[row["LabelName"]]], float(row["XMin"]),
                                      float(row["XMax"]), float(row["YMin"]), float(row["YMax"]))
                if box:
                    per_image[row["ImageID"]].append(box)
        for image_id, boxes in per_image.items():
            if image_id not in depiction:
                records.append(Record("openimages", image_id,
                                      OI_IMAGE_URL.format(folder=folder, image_id=image_id), split, boxes))
    return records


def fetch_record(session, rec: Record, cache_dir: Path = CACHE_DIR) -> Optional[Path]:
    """Download, validate, downscale and cache one image + its unified YOLO label."""
    import cv2

    img_path = cache_dir / rec.source / f"{rec.key}.jpg"
    lbl_path = img_path.with_suffix(".txt")
    if img_path.exists() and lbl_path.exists():
        if not rec.pixel_xywh:  # normalized labels: refresh so converter fixes apply to the cache
            text = format_label(rec.boxes)
            if lbl_path.read_text(encoding="utf-8") != text:
                _atomic_write(lbl_path, text.encode("utf-8"))
        return img_path
    try:
        data = http_get(session, rec.url)
    except Exception as exc:  # noqa: BLE001 - a single failed image must not stop the build
        print(f"[skip] {rec.uid}: {exc}")
        return None
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None or min(img.shape[:2]) < 32:
        print(f"[skip] {rec.uid}: not a decodable image")
        return None
    h, w = img.shape[:2]
    boxes = [coco_to_yolo(*b, w, h) for b in rec.boxes] if rec.pixel_xywh else list(rec.boxes)
    boxes = [b for b in boxes if b]
    if not boxes:
        return None
    scale = MAX_SIDE / max(h, w)
    if scale < 1.0:
        img = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        return None
    _atomic_write(lbl_path, format_label(boxes).encode("utf-8"))
    _atomic_write(img_path, enc.tobytes())
    return img_path


# ----------------------------------------------------------------------------- pipeline
def collect_records(use_oi_train: bool = True) -> list[Record]:
    session = _session()
    records = rod_records(session) + rdd_records(session) + openimages_records(session, use_oi_train)
    by_source = defaultdict(int)
    for r in records:
        by_source[r.source] += 1
    print(f"[records] available hazard images per source: {dict(by_source)}")
    return records


def download(records: list[Record], workers: int = 16) -> None:
    session = _session()
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for _ in pool.map(lambda r: fetch_record(session, r), records):
            done += 1
            if done % 250 == 0:
                print(f"[download] {done}/{len(records)}", flush=True)


def build(records: list[Record], out_dir: Path = OUT_DIR) -> dict:
    """Dedupe cached images, write the final YOLO dataset and a class-balance report."""
    import cv2

    cached = [r for r in records
              if (CACHE_DIR / r.source / f"{r.key}.jpg").exists() and (CACHE_DIR / r.source / f"{r.key}.txt").exists()]

    def _hash(rec: Record) -> tuple[str, str, int]:
        img = cv2.imread(str(CACHE_DIR / rec.source / f"{rec.key}.jpg"), cv2.IMREAD_GRAYSCALE)
        return rec.uid, rec.split, dedupe_hash(img)

    with ThreadPoolExecutor(max_workers=8) as pool:
        hashes = list(pool.map(_hash, cached))
    keep = resolve_duplicates(hashes)

    for sub in ("images", "labels"):
        shutil.rmtree(out_dir / sub, ignore_errors=True)
    entries, per_source = [], defaultdict(lambda: defaultdict(int))
    for rec in cached:
        if rec.uid not in keep:
            continue
        src_img = CACHE_DIR / rec.source / f"{rec.key}.jpg"
        boxes = parse_label((CACHE_DIR / rec.source / f"{rec.key}.txt").read_text(encoding="utf-8"))
        dst_img = out_dir / "images" / rec.split / f"{rec.uid}.jpg"
        dst_img.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(src_img, dst_img)
        except OSError:
            shutil.copy2(src_img, dst_img)
        dst_lbl = out_dir / "labels" / rec.split / f"{rec.uid}.txt"
        dst_lbl.parent.mkdir(parents=True, exist_ok=True)
        dst_lbl.write_text(format_label(boxes), encoding="utf-8")
        entries.append((rec.split, boxes))
        for cid in {b[0] for b in boxes}:
            per_source[rec.source][CLASS_NAMES[cid]] += 1
    yaml_path = write_data_yaml(out_dir)
    report = {
        "classes": CLASS_NAMES,
        "data_yaml": str(yaml_path),
        "selected_records": len(records),
        "downloaded": len(cached),
        "duplicates_dropped": len(cached) - len(keep),
        "balance": class_balance(entries),
        "images_per_source_and_class": {s: dict(c) for s, c in per_source.items()},
        "sources": SOURCES,
    }
    text = json.dumps(report, indent=2)
    (out_dir / "report.json").write_text(text, encoding="utf-8")
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(text, encoding="utf-8")
    return report


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--build-only", action="store_true", help="skip downloads, rebuild from cache")
    parser.add_argument("--no-oi-train", action="store_true",
                        help="skip streaming the 2.2 GB Open Images train CSV (fewer door/stairs images)")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args(argv)

    records = select_capped(collect_records(use_oi_train=not args.no_oi_train))
    print(f"[select] {len(records)} images after per-class caps")
    if not args.build_only:
        download(records, workers=args.workers)
    report = build(records)
    print(json.dumps({k: report[k] for k in ("downloaded", "duplicates_dropped", "balance")}, indent=2))


if __name__ == "__main__":
    main()
