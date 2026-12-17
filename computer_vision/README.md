# Member 2 — Computer Vision & Object Detection

A self-contained ESP32-CAM object detection module using OpenCV, pretrained YOLOv8n (COCO weights), and Ultralytics ByteTrack. It is designed to be copied into the project repository as a new `computer_vision/` folder; it does not replace or edit existing project files.

## Features

- Reads the ESP32-CAM HTTP/MJPEG stream using OpenCV.
- Retries automatically when the camera stream drops or is unavailable.
- Resizes wide frames before inference to reduce processing cost.
- Runs pretrained `yolov8n.pt`; training is not required for common COCO classes.
- Uses ByteTrack with persistent track IDs across consecutive frames.
- Displays bounding boxes, class names, confidence scores, IDs, and FPS.
- Prints each newly seen tracked object once per track ID.
- Returns structured, JSON-serializable detections and optionally saves JSONL output.
- Reports measured runtime FPS and average inference time at shutdown.
- Automatically chooses CUDA GPU, Apple MPS, or CPU. CUDA half precision is enabled only when CUDA is selected.

## 1. Install

Use Python 3.10 or newer. From the repository root, run:

```bash
python -m venv .venv
```

Activate it:

**Windows PowerShell**

```powershell
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
source .venv/bin/activate
```

Install packages:

```bash
python -m pip install --upgrade pip
python -m pip install -r computer_vision/requirements.txt
```

Ultralytics installs PyTorch as a dependency. For an NVIDIA RTX 4050, install the CUDA-enabled PyTorch build supported by the installed NVIDIA driver using the official selector at https://pytorch.org/get-started/locally/. Then verify it:

```bash
python -c "import torch; print('CUDA available:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU/MPS mode')"
```

If CUDA is available, the program selects GPU 0 automatically. On Apple Silicon it selects MPS when available; otherwise it uses CPU.

## 2. Set the ESP32-CAM stream URL

Connect the ESP32-CAM and computer to the same Wi-Fi network. Find the IP address printed by the ESP32-CAM firmware's serial monitor. The stream endpoint depends on the firmware; common examples are:

- `http://CAMERA_IP:81/stream`
- `http://CAMERA_IP/stream`

Replace `CAMERA_IP` with the actual camera IP. Do not use either example unchanged.

## 3. Run

Run from the repository root:

```bash
python -m computer_vision.main --source "http://CAMERA_IP:81/stream"
```

The first run downloads `yolov8n.pt` automatically. Press **Q** or **Esc** in the video window to stop.

Optional output files:

```bash
python -m computer_vision.main --source "http://CAMERA_IP:81/stream" --jsonl outputs/detections.jsonl --report outputs/performance.json
```

## 4. Useful options

```text
--source          ESP32-CAM stream URL, or webcam index such as 0
--model           Model weights (default: yolov8n.pt)
--conf            Confidence threshold (default: 0.35)
--imgsz           YOLO inference size (default: 640)
--max-width       Maximum camera frame width (default: 640; use 0 to disable resizing)
--process-every   Detect every Nth frame (default: 1; keep 1 for best tracking continuity)
--device          auto, cpu, mps, or 0 for the first CUDA GPU (default: auto)
--jsonl           Optional per-frame detection output file
--report          Optional final performance report file
--headless        Run without a display window
```

For example, to force the RTX 4050:

```bash
python -m computer_vision.main --source "http://CAMERA_IP:81/stream" --device 0
```

To test with a USB webcam instead of ESP32-CAM:

```bash
python -m computer_vision.main --source 0
```

## 5. Structured detection output

`ObjectDetector.process_frame(frame)` returns `(data, annotated_frame)`. The `data` object is JSON-serializable and has this shape:

```json
{
  "timestamp": "2026-01-01T10:00:00+00:00",
  "device": "0",
  "inference_ms": 24.5,
  "frame_width": 640,
  "frame_height": 480,
  "objects": [
    {
      "class_id": 0,
      "class_name": "person",
      "confidence": 0.91,
      "bbox_xyxy": [100.0, 50.0, 250.0, 420.0],
      "track_id": 1,
      "is_new": true
    }
  ]
}
```

The numbers above are an example of the output format, not measured project results. A `track_id` can be `null` when the tracker has not assigned an ID yet. `is_new` is true only on the first observation of a tracked ID during the current run.

## 6. Performance testing

Test in at least two conditions (for example, good lighting and low lighting). Keep the camera, scene, and duration comparable. Record the generated performance report for each run and compare:

- `average_runtime_fps`: processed frames per second over the full run.
- `average_inference_ms`: average model + tracker call time per processed frame.
- `inference_only_fps_estimate`: 1000 divided by average inference milliseconds; this excludes camera and display overhead.
- `processed_frames` and `skipped_frames`.

Do not claim a measured FPS until you have run the program on the actual camera and target laptop. For accurate tracking, start with `--process-every 1`; skipping frames can reduce tracking continuity.

## 7. Dataset and training

The default `yolov8n.pt` checkpoint is pretrained on COCO classes. No initial training is required. Fine-tuning on a custom dataset is optional and should only be added if the project needs objects outside the pretrained classes.

## 8. Integration note

This folder is isolated from other team members' modules. Copy `computer_vision/` into the repository root and commit it on your own feature branch. Run the commands from the repository root so `python -m computer_vision.main` can import the package.
