# depth — monocular metric depth for per-object distances

Gives every YOLO box an approximate distance in metres from a single ESP32-CAM frame, so the
app can say "Person, 2 metres ahead" for objects the two ToF sensors (max 2 m, narrow cone)
cannot see. When the front ToF sensor does see something, `calibrate()` uses that reading to
correct the model's overall scale.

## Model and license

| | Indoor (default) | Outdoor |
|---|---|---|
| Hub id | `depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf` | `depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf` |
| Alias | `"indoor"` | `"outdoor"` |
| Fine-tuned on | Hypersim (synthetic indoor) | Virtual KITTI 2 (synthetic driving) |
| Output | metres, `sigmoid * max_depth` | metres |
| `max_depth` | 20 m | 80 m |
| Size | 24.8 M params, ~99 MB weights | same |

Both ids exist and load with `transformers` (`DepthAnythingForDepthEstimation`,
`depth_estimation_type: "metric"` in `config.json`). Weights go to the Hugging Face cache under
`<repo>/.cache/huggingface/hub` (or `$HF_HOME/hub`), which is gitignored.

**License (check before any commercial use):** the two HF model cards carry no license tag.
The upstream repo (github.com/DepthAnything/Depth-Anything-V2) states "Depth-Anything-V2-Small
model is under the Apache-2.0 license" (Base/Large/Giant are CC-BY-NC-4.0). The metric
checkpoints are fine-tuned on Hypersim (CC BY-SA 3.0) and Virtual KITTI 2
(CC BY-NC-SA 3.0, **non-commercial**). Fine for this student project; treat the outdoor model
in particular as non-commercial until the authors say otherwise.

**Why indoor is the default:** on the indoor and street photos we tried, the outdoor model put
everything 2-4x farther than the indoor model (a seated laptop user at ~4 m, see below), which
is wrong for the near-range alerts that matter to a walking user. The indoor model is capped at
20 m, which is plenty for announcements. Use `DepthEstimator("outdoor")` to experiment on streets.

## API

```python
from depth import DepthEstimator

est = DepthEstimator()            # indoor, device="auto", input_size=518, fp16 on CUDA, scale=1.0
est.load(); est.warm_up()         # optional: otherwise the first estimate() loads lazily

depth = est.estimate(frame_bgr)   # HxW float32 metres at the frame's own size
d = est.object_distance(depth, [x1, y1, x2, y2])      # float metres or None
ds = est.distances(frame_bgr, [b1, b2, b3])           # one depth pass, list[float | None]
path_m = est.nearest_obstacle(depth, region="center") # lower third, middle column band
if tof.front_cm is not None and tof.front_cm <= 200:
    est.calibrate(tof.front_cm, depth)                # nudges est.scale from the ToF reading
print(est.last_latency_ms, est.scale)
```

- `load()` is lazy, idempotent and thread-safe; forward passes are serialised by a lock, so one
  estimator can be shared by the camera thread and others. Torch kernels release the GIL.
- `object_distance(depth, bbox, method="lower_center")`: clips the box to the frame, samples the
  middle half horizontally and 30-90 % vertically (corners and top are usually background, the
  last row is often floor), drops NaN/inf/<=5 cm pixels and returns the **30th percentile**.
  Background leaks in as the far tail, so a low percentile picks the object; 30 rather than 0-10
  keeps single noisy pixels out. Boxes under 4 px a side use the whole box. Returns `None` when
  the box is outside the frame, degenerate, or has too few valid pixels. Other methods:
  `"center"`, `"full"`.
- `nearest_obstacle(depth, region)`: 5th percentile in the lower third of the frame; regions
  `center` (walking path), `left`, `right`, `full`. The floor is in this band, so on open ground
  it reports the floor distance (~1-2 m for a head-mounted camera); alert on values well below that.
- `calibrate(measured_cm, depth, region="center")`: uses the central 20 % patch (the front ToF
  cone). Readings outside (0, 2 m] are ignored. Each reading gives a scale `scale * measured /
  median(patch)`; the median of the last 5 is clamped to [0.5, 2.0] and `scale` moves 30 % of
  the way to it (`calibration_alpha`). `depth` must come from `estimate()` (it already includes
  the current scale). `reset_calibration()` restores 1.0.
- `est.last_depth_map` keeps the most recent map, e.g. for `nearest_obstacle` after `distances()`.

## Latency (RTX 3050 6 GB Laptop, torch 2.14 + CUDA 12.6)

End-to-end `estimate()` on one 320x240 frame (preprocess, forward, upsample, copy to CPU);
10 warm-up runs, then **100 timed runs per config**. `input_size` is the shorter side fed to the
network (multiple of 14; aspect kept, so 518 means 518x686). VRAM = `torch.cuda.max_memory_allocated`
including weights. Raw data: [`reports/benchmark.json`](reports/benchmark.json)
(`python -m depth.benchmark`).

Indoor model (the GPU was idle when this part started; a YOLO training job started on the same GPU
during the run, which reached 90 % utilisation by the end):

| input_size | network input | FP16 median / p95 ms | FP16 VRAM MB | FP32 median / p95 ms | FP32 VRAM MB |
|---:|---|---:|---:|---:|---:|
| 252 | 252x336 | 11.7 / 14.0 | 112 | 15.0 / 16.8 | 181 |
| 308 | 308x406 | 14.7 / 17.2 | 128 | 21.2 / 22.0 | 202 |
| 364 | 364x490 | 17.2 / 19.0 | 147 | 32.5 / 35.0 | 229 |
| **518** | 518x686 | **36.2 / 41.5** | 215 | 77.9 / 91.7 | 315 |

The outdoor model has the same architecture; its rows in the JSON were measured under the
concurrent training load and are noisier (FP16 518: 36.1 / 46.4 ms).

**Default `input_size=518`, FP16:** it is the resolution the model was trained and is meant to run
at (the upstream `infer_image` resizes the shorter side to 518), it fits the ~40 ms budget (YOLO
~16 ms + depth ~36 ms of the 200 ms per frame at 5 FPS), and smaller inputs bias distances
farther (below). If the GPU is busy, `input_size=364` (~17 ms) is the fallback; then calibrate,
because it reads ~18-35 % farther.

## Accuracy — what was and wasn't validated

**No ground truth was measured.** The ESP32-CAM (`http://192.168.4.1/capture`) was not reachable,
so the checks used 3 laptop-webcam frames (640x480 centre-cropped and resized to 320x240) and two
real photos shipped with ultralytics (`bus.jpg`, `zidane.jpg`), with YOLOv8n boxes:

| Scene | Indoor @518 | Outdoor @518 | Plausible |
|---|---|---|---|
| Webcam: user seated at the laptop | person 1.10-1.14 m | person 3.9-4.0 m | ~0.5-0.8 m (assumed, not measured) |
| bus.jpg (street) | people 2.8-3.4 m, bus 4.6 m | people 5.3-6.4 m, bus 8.2 m | a few metres; bus behind people |
| zidane.jpg | people 1.4-1.8 m | people 6.2-6.8 m | unknown (telephoto press photo) |

Observations:
- **Relative ordering looked right** where it could be judged (bus.jpg: the people standing in
  front of the bus read nearer than the bus), and frame-to-frame values were stable (webcam frames
  within +-0.04 m), so "nearer / farther" and "approaching" cues are the most reliable output.
- **Absolute scale is not.** Indoors at arm's length the indoor model overestimated by roughly
  40-100 %; the outdoor model by 5-8x. Expect errors of tens of percent on uncalibrated frames.
  The model cards publish no accuracy numbers for these Small checkpoints; the paper's metric
  results are for larger models fine-tuned in-domain and do not apply to zero-shot use on
  320x240 ESP32 frames.
- **Scale depends on input size and camera field of view.** The same frame read 36 % farther at
  252 than at 518 (indoor; `input_size_sensitivity` in the JSON), and a wide-angle lens makes
  things look smaller, hence farther. So the ESP32's lens (modules are sold with standard and
  wide/fisheye lenses) will have its own bias. Mitigation: `calibrate()` with the front ToF whenever it reads
  <= 2 m, and/or pass a fixed `scale=` measured once for the real camera.
- Very low light, motion blur and plain walls/glass (little texture) make monocular depth worse.

## Files

- `estimator.py` — `DepthEstimator`
- `benchmark.py` — latency + sanity-check benchmark, writes `reports/benchmark.json`
- `../tests/test_depth.py` — unit tests with a mocked model (no GPU, no download)
