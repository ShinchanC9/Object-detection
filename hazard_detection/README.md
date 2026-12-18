# Hazard detection (stairs, pothole, door, pole)

The app's main detector is COCO-pretrained YOLOv8n. It covers people, vehicles, chairs and
benches, but it has no class for the hazards that matter most to a blind pedestrian. This
package builds a dataset from openly licensed sources, fine-tunes YOLOv8n on it, and wraps
the result as `HazardDetector` for the live ESP32-CAM loop.

## Classes

| id | class (spoken word) | sources |
|---:|---|---|
| 0 | `stairs`  | ROD-Dataset "Stairs", Open Images "Stairs" |
| 1 | `pothole` | RDD2022 D40 "pothole" |
| 2 | `door`    | Open Images "Door" |
| 3 | `pole`    | ROD-Dataset "Electrical Pole" |

Classes that were dropped because no usable openly licensed detection data was found:

- **curb/kerb**: the only candidate (`Zhonghua/Curbs_dataset`) holds about 120 stereo frames
  with colour-overlay masks, not boxes.
- **wet floor / puddle**: no box-labelled dataset was found on the Hugging Face Hub or in
  Open Images.
- **open door**: Open Images labels every *door*, open or closed, so the class and the
  spoken word are both `door`.

## Sources and licenses

| source | url | license | used for |
|---|---|---|---|
| ROD-Dataset (Real-Time Obstacle Detection, YOLO), rev `05e2d6f` | https://huggingface.co/datasets/ashirkhurram07/Obstacle-Detection-Dataset-YOLO | MIT (dataset card); its aggregated Roboflow Universe sources keep their original licenses | stairs, pole |
| RDD2022, 4-class YOLO export, rev `992911b` | https://huggingface.co/datasets/dronefreak/RDD2022 (original: https://doi.org/10.6084/m9.figshare.21431547) | CC BY-SA 4.0 | pothole |
| Open Images V7 boxes (v5 val/test + v6 train CSVs) | https://storage.googleapis.com/openimages/web/index.html | annotations CC BY 4.0; images listed by Google as CC BY 2.0 | stairs, door |

Because RDD2022 is CC BY-SA 4.0, weights trained on it should be shared with attribution
under compatible terms. Image counts per class and source are in
[`reports/dataset_summary.json`](reports/dataset_summary.json).

## How to run (from the repository root)

```powershell
.venv\Scripts\python -m hazard_detection.dataset     # download + build data/hazards (about 1 GB, resumable)
.venv\Scripts\python -m hazard_detection.train       # about 55 min on an RTX 3050 -> models/hazards_yolov8n.pt
.venv\Scripts\python -m hazard_detection.evaluate    # mAP + latency -> reports/metrics.json
.venv\Scripts\python -m pytest -q tests/test_hazard_detection.py
```

- `dataset.py`: Streams metadata and downloads only the images that contain a hazard
  class. It downscales them to a 640 px longest side, converts the labels to the unified
  class list, applies per-class caps, and removes flip-invariant dHash duplicates (when a
  duplicate group touches val, only the val copy is kept). It then writes
  `data/hazards/{images,labels}/{train,val}`, `data.yaml` and a class-balance report.
  Downloads are treated as untrusted data: only CSV, Parquet and JSON are parsed, images
  are decoded with OpenCV, and nothing from a dataset is executed.
- `train.py`: Fine-tunes `yolov8n.pt` at imgsz 416 with batch 32 (about 3 GB of VRAM),
  AdamW, a cosine learning rate and a wall-clock budget. Besides the ultralytics
  augmentations it applies `WearableDegrade`, which simulates the ESP32-CAM: 320x240
  resampling, motion blur and defocus, low light with sensor noise, and JPEG quality 15-60.
- `evaluate.py`: Reports mAP on the val split, overall and per class, plus end-to-end FP16
  `predict` latency on 320x240 frames.

## Runtime use

```python
from hazard_detection import HazardDetector

det = HazardDetector()          # models/hazards_yolov8n.pt, conf 0.4, imgsz 416, device auto
det.detect(frame_bgr)
# [{"label": "stairs", "confidence": 0.82, "bbox": [x1, y1, x2, y2], "track_id": None, "hazard": True}]
```

The model loads lazily and runs in FP16 on CUDA. If the weights are missing, it raises
`FileNotFoundError` with the commands to build and train.

## Results

See [`reports/metrics.json`](reports/metrics.json). The table is filled in from that file.

Training: YOLOv8n from COCO weights, imgsz 416, batch 32 (about 2.2 GB VRAM), 78 epochs in
54.6 min wall clock (`time=0.9` h budget) on an RTX 3050 6 GB laptop GPU. The data was 7,033
train and 1,488 val images.

Accuracy on the val split, best checkpoint, FP16, conf 0.001 / IoU 0.7 (ultralytics `val`).
The main columns are at imgsz 416; the last column is mAP50 at imgsz 320:

| class | val images / boxes | P | R | mAP50 | mAP50-95 | mAP50 @320 |
|---|---|---:|---:|---:|---:|---:|
| stairs | 500 / 690 | 0.734 | 0.756 | 0.800 | 0.550 | 0.814 |
| pothole | 450 / 652 | 0.757 | 0.630 | 0.704 | 0.392 | 0.670 |
| door | 500 / 709 | 0.717 | 0.425 | 0.529 | 0.336 | 0.520 |
| pole | 47 / 50 | 0.853 | 0.660 | 0.663 | 0.467 | 0.663 |
| **all** | 1488 / 2101 | 0.765 | 0.618 | **0.674** | **0.436** | 0.667 |

Latency is end-to-end `model.predict` time (preprocess, FP16 inference and NMS) on 320x240
frames (val images resized to the ESP32-CAM size), with `torch.cuda.synchronize`, 200 timed
frames after 20 warm-up frames:

| imgsz | mean ms | median ms | p95 ms | mean FPS |
|---:|---:|---:|---:|---:|
| 320 | 9.5 | 8.4 | 15.78 | 105.2 |
| 416 | 9.08 | 8.35 | 13.97 | 110.1 |

At about 9 ms per frame, both sizes are far below the camera's 200 ms frame interval (5 FPS).
Python and preprocessing overhead dominate the time, so imgsz 416 costs nothing over 320,
and it is the default because door and pothole recall are higher at 416.

## Limitations

- Pothole images come from car-mounted phones looking at roads, not from a head-worn camera
  looking at a sidewalk. D40 also covers rutting, bumps and separation.
- ROD and Open Images train labels are not exhaustive. A pole in a "stairs" image may be
  unlabelled, which teaches the model to ignore some poles.
- Pole has the fewest images (ROD only, about 190 train / 50 val). Part of ROD (the IMG_14xxx
  block, plus some of 20xxx/23xxx) draws "Electrical Pole" boxes over road dividers and
  kerbs. `dataset.py` therefore drops pole boxes that are wider than tall, which removes
  about 40% of ROD's pole boxes.
- Open Images "Door" covers open and closed doors, so the model cannot tell whether a door
  is open.
- The val split comes from the same source distributions, so real ESP32-CAM footage will
  score lower. Collect and label a few hundred frames from the actual glasses before
  trusting the numbers.
