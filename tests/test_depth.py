"""Unit tests for the monocular metric depth module (no GPU or model download needed)."""

from __future__ import annotations

from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from depth.estimator import (  # noqa: E402
    INDOOR_MODEL_ID,
    OUTDOOR_MODEL_ID,
    DepthEstimator,
)


class FakeDepthModel(torch.nn.Module):
    """Stands in for DepthAnythingForDepthEstimation: constant depth at the network size."""

    def __init__(self, value: float = 3.0) -> None:
        super().__init__()
        self.value = value
        self.config = SimpleNamespace(max_depth=20)
        self.input_shapes: list[tuple[int, ...]] = []

    def forward(self, pixel_values: torch.Tensor) -> SimpleNamespace:
        self.input_shapes.append(tuple(pixel_values.shape))
        n, _, h, w = pixel_values.shape
        return SimpleNamespace(predicted_depth=torch.full((n, h, w), self.value))


class MockedEstimator(DepthEstimator):
    def __init__(self, *args, value: float = 3.0, load_delay: float = 0.0, **kwargs) -> None:
        kwargs.setdefault("device", "cpu")
        super().__init__(*args, **kwargs)
        self.fake = FakeDepthModel(value)
        self.load_calls = 0
        self.load_delay = load_delay

    def _load_model(self) -> FakeDepthModel:
        self.load_calls += 1
        time.sleep(self.load_delay)
        return self.fake


def _frame(h: int = 240, w: int = 320) -> np.ndarray:
    return np.random.default_rng(0).integers(0, 255, (h, w, 3), dtype=np.uint8)


# --------------------------------------------------------------------- estimate / load
def test_estimate_returns_metres_at_original_frame_size() -> None:
    est = MockedEstimator(value=3.0, input_size=252)
    depth = est.estimate(_frame(240, 320))
    assert depth.shape == (240, 320)
    assert depth.dtype == np.float32
    assert np.allclose(depth, 3.0)
    _, _, nh, nw = est.fake.input_shapes[-1]
    assert (nh, nw) == (252, 336) and nh % 14 == 0 and nw % 14 == 0
    assert est.last_latency_ms is not None and est.last_latency_ms >= 0
    assert est.last_depth_map is depth


def test_estimate_resizes_back_for_other_frame_sizes() -> None:
    est = MockedEstimator(input_size=300)  # rounded to a multiple of 14
    assert est.input_size == 294
    assert est.estimate(_frame(97, 211)).shape == (97, 211)


def test_scale_multiplies_depth() -> None:
    est = MockedEstimator(value=2.0, scale=1.5)
    assert np.allclose(est.estimate(_frame()), 3.0)


def test_estimate_rejects_non_bgr_input() -> None:
    with pytest.raises(ValueError):
        MockedEstimator().estimate(np.zeros((240, 320), dtype=np.uint8))


def test_fp16_disabled_on_cpu_and_max_depth_read() -> None:
    est = MockedEstimator(fp16=True).load()
    assert est.fp16 is False and est.device == "cpu" and est.max_depth == 20


def test_model_aliases() -> None:
    assert DepthEstimator("indoor").model_id == INDOOR_MODEL_ID
    assert DepthEstimator("outdoor").model_id == OUTDOOR_MODEL_ID
    assert DepthEstimator().model_id == INDOOR_MODEL_ID
    assert DepthEstimator("org/custom").model_id == "org/custom"


def test_construction_is_lazy() -> None:
    est = MockedEstimator()
    assert not est.loaded and est.load_calls == 0
    est.load()
    est.load()
    assert est.loaded and est.load_calls == 1


def test_lazy_load_called_once_under_concurrency() -> None:
    est = MockedEstimator(load_delay=0.05)
    errors: list[BaseException] = []
    barrier = threading.Barrier(8)

    def worker() -> None:
        try:
            barrier.wait()
            assert est.estimate(_frame()).shape == (240, 320)
        except BaseException as exc:  # noqa: BLE001 - surface thread failures
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert est.load_calls == 1
    assert len(est.fake.input_shapes) == 8


def test_warm_up_runs_inference() -> None:
    est = MockedEstimator()
    est.warm_up(runs=2)
    assert len(est.fake.input_shapes) == 2


def test_distances_single_pass_for_all_boxes() -> None:
    est = MockedEstimator(value=4.0)
    out = est.distances(_frame(), [[10, 10, 100, 100], [200, 50, 300, 200], [500, 500, 600, 600]])
    assert len(est.fake.input_shapes) == 1
    assert out[0] == pytest.approx(4.0) and out[1] == pytest.approx(4.0) and out[2] is None


def test_distances_empty_does_not_load() -> None:
    est = MockedEstimator()
    assert est.distances(_frame(), []) == []
    assert est.load_calls == 0


# ------------------------------------------------------------------- object_distance
def _scene_with_object(obj_m: float = 2.0, bg_m: float = 10.0) -> np.ndarray:
    depth = np.full((240, 320), bg_m, dtype=np.float32)
    depth[80:200, 130:190] = obj_m  # object: 60 px wide, 120 px tall
    return depth


def test_object_distance_ignores_background_in_loose_box() -> None:
    depth = _scene_with_object()
    # Box is ~2x wider than the object, so ~half of it is 10 m background.
    assert DepthEstimator.object_distance(depth, [100, 70, 220, 205]) == pytest.approx(2.0)
    # Taking the plain median of the full box would be fooled; the robust estimate is not.
    assert DepthEstimator.object_distance(depth, [100, 70, 220, 205], method="full") < 10.0


def test_object_distance_robust_to_zeros_and_nans() -> None:
    depth = _scene_with_object()
    depth[80:200:2, 130:190] = np.nan
    depth[81:200:4, 130:190] = 0.0
    depth[83:200:8, 130:190] = np.inf
    assert DepthEstimator.object_distance(depth, [130, 80, 190, 200]) == pytest.approx(2.0)


def test_object_distance_all_invalid_returns_none() -> None:
    depth = np.full((240, 320), np.nan, dtype=np.float32)
    assert DepthEstimator.object_distance(depth, [10, 10, 100, 100]) is None
    assert DepthEstimator.object_distance(np.zeros((240, 320), np.float32), [10, 10, 100, 100]) is None


def test_object_distance_tiny_boxes() -> None:
    depth = _scene_with_object()
    assert DepthEstimator.object_distance(depth, [150, 100, 151, 101]) == pytest.approx(2.0)
    assert DepthEstimator.object_distance(depth, [150, 100, 152.5, 103]) == pytest.approx(2.0)
    assert DepthEstimator.object_distance(depth, [150, 100, 150, 100]) is None  # zero area


def test_object_distance_boxes_outside_frame() -> None:
    depth = _scene_with_object()
    assert DepthEstimator.object_distance(depth, [400, 300, 500, 400]) is None
    assert DepthEstimator.object_distance(depth, [-100, -100, -10, -10]) is None
    # Partially outside: clipped to the frame, still measured.
    assert DepthEstimator.object_distance(depth, [130, -500, 190, 200]) == pytest.approx(2.0)
    # Reversed corners are normalised; NaN coordinates are rejected.
    assert DepthEstimator.object_distance(depth, [190, 200, 130, 80]) == pytest.approx(2.0)
    assert DepthEstimator.object_distance(depth, [np.nan, 0, 10, 10]) is None
    assert DepthEstimator.object_distance(depth, [1, 2, 3]) is None


def test_object_distance_unknown_method() -> None:
    with pytest.raises(ValueError):
        DepthEstimator.object_distance(_scene_with_object(), [0, 0, 10, 10], method="mean")


# ---------------------------------------------------------------------- calibrate
def _flat(value: float) -> np.ndarray:
    return np.full((240, 320), value, dtype=np.float32)


def test_calibrate_smooths_towards_ratio() -> None:
    est = DepthEstimator(calibration_alpha=0.3)
    # ToF says 1.2 m, model says 1.0 m -> target scale 1.2; EMA moves 30 % of the way.
    assert est.calibrate(120, _flat(1.0)) == pytest.approx(1.06)
    for _ in range(40):
        est.calibrate(120, _flat(1.0) * est.scale)  # depth maps from estimate() include scale
    assert est.scale == pytest.approx(1.2, rel=1e-3)


def test_calibrate_clamps_scale() -> None:
    low, high = DepthEstimator(calibration_alpha=1.0), DepthEstimator(calibration_alpha=1.0)
    assert low.calibrate(50, _flat(5.0)) == pytest.approx(0.5)     # ratio 0.1 -> 0.5
    assert high.calibrate(200, _flat(0.5)) == pytest.approx(2.0)   # ratio 4.0 -> 2.0


def test_calibrate_ignores_out_of_range_readings() -> None:
    est = DepthEstimator(scale=1.1)
    for bad in (None, 0, -5, 250, float("nan"), float("inf")):
        assert est.calibrate(bad, _flat(1.0)) == pytest.approx(1.1)
    assert est.calibrate(100, _flat(np.nan)) == pytest.approx(1.1)


def test_calibrate_median_rejects_single_outlier() -> None:
    est = DepthEstimator(calibration_alpha=1.0, calibration_window=5)
    for _ in range(4):
        est.calibrate(100, _flat(1.0) * est.scale)
    est.calibrate(190, _flat(1.0) * est.scale)  # one wild reading (e.g. ToF hit a different surface)
    assert est.scale == pytest.approx(1.0)


def test_calibrate_uses_center_region_only() -> None:
    depth = _flat(10.0)
    depth[96:144, 128:192] = 1.0  # central 20 % patch where the front ToF points
    est = DepthEstimator(calibration_alpha=1.0)
    assert est.calibrate(150, depth) == pytest.approx(1.5)
    with pytest.raises(ValueError):
        est.calibrate(150, depth, region="left")


def test_reset_calibration() -> None:
    est = DepthEstimator(calibration_alpha=1.0)
    est.calibrate(150, _flat(1.0))
    est.reset_calibration()
    assert est.scale == 1.0


# ------------------------------------------------------------------ nearest_obstacle
def test_nearest_obstacle_lower_center_band() -> None:
    depth = _flat(5.0)
    depth[180:230, 140:180] = 0.8  # obstacle in the walking path
    assert DepthEstimator.nearest_obstacle(depth) == pytest.approx(0.8)
    assert DepthEstimator.nearest_obstacle(depth, region="left") == pytest.approx(5.0)
    assert DepthEstimator.nearest_obstacle(depth, region="full") == pytest.approx(0.8)


def test_nearest_obstacle_ignores_upper_frame_and_side_regions() -> None:
    depth = _flat(5.0)
    depth[10:60, 140:180] = 0.5     # overhead, not in the lower third
    depth[180:230, 10:60] = 0.7     # left side of the path
    assert DepthEstimator.nearest_obstacle(depth) == pytest.approx(5.0)
    assert DepthEstimator.nearest_obstacle(depth, region="left") == pytest.approx(0.7)


def test_nearest_obstacle_robust_to_single_noisy_pixel_and_invalid() -> None:
    depth = _flat(3.0)
    depth[200, 160] = 0.1       # one spurious pixel does not trigger an alert
    depth[170:240, 110:150] = np.nan
    assert DepthEstimator.nearest_obstacle(depth) == pytest.approx(3.0)
    assert DepthEstimator.nearest_obstacle(_flat(np.nan)) is None
    with pytest.raises(ValueError):
        DepthEstimator.nearest_obstacle(depth, region="up")
