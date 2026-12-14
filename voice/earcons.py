"""Proximity beeps ("earcons"): the fastest obstacle warning, like a car parking sensor.

A beep starts within about 20 ms of a sensor reading, long before any speech can start.
* Front obstacle: centre beep. It repeats faster and higher-pitched as the obstacle gets closer.
* Left / right obstacle: lower beep, panned to that ear (works with earphones).
* Nothing near: silence.
Speech ("Stop. Obstacle, 40 centimetres.") follows through the alert manager.
"""

from __future__ import annotations

import threading
import time
from typing import Callable, Optional

import numpy as np

from config import (
    AUDIO_SAMPLE_RATE,
    BEEP_VOLUME,
    DISTANCE_CRITICAL_CM,
    DISTANCE_WARNING_CM,
    SENSOR_STALE_SEC,
    SIDE_WARNING_CM,
)

PAN = {"front": 0.0, "left": -1.0, "right": 1.0}

# PlayFn(samples, pan, volume) -> None
PlayFn = Callable[[np.ndarray, float, float], None]


def tone(freq_hz: float, duration_sec: float, samplerate: int = AUDIO_SAMPLE_RATE) -> np.ndarray:
    """Sine beep with 5 ms fade in/out (no clicks)."""
    n = int(samplerate * duration_sec)
    t = np.arange(n, dtype=np.float32) / samplerate
    wave = np.sin(2 * np.pi * freq_hz * t).astype(np.float32)
    fade = min(n // 2, int(0.005 * samplerate))
    if fade:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        wave[:fade] *= ramp
        wave[-fade:] *= ramp[::-1]
    return wave


def beep_pattern(direction: str, distance_cm: Optional[float]) -> Optional[tuple[float, float]]:
    """(interval_sec, frequency_hz) for a reading, or None = no beeping."""
    if distance_cm is None or distance_cm <= 0:
        return None
    if direction == "front":
        if distance_cm < DISTANCE_CRITICAL_CM / 2:
            return 0.12, 1500.0  # almost continuous: about to hit it
        if distance_cm < DISTANCE_CRITICAL_CM:
            return 0.25, 1200.0
        if distance_cm < DISTANCE_WARNING_CM:
            return 0.6, 900.0
        return None
    if distance_cm < SIDE_WARNING_CM:
        return 0.5, 600.0
    return None


class ProximityBeeper:
    """Background thread that beeps according to the latest front/left/right readings."""

    def __init__(self, play: PlayFn, stale_after: float = SENSOR_STALE_SEC, beep_sec: float = 0.06,
                 samplerate: int = AUDIO_SAMPLE_RATE) -> None:
        self._play = play
        self.samplerate = samplerate
        self.stale_after = stale_after
        self._tones: dict[float, np.ndarray] = {}
        self._beep_sec = beep_sec
        self._readings: dict[str, tuple[Optional[float], float]] = {}
        self._last_beep: dict[str, float] = {}
        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self.beeps = 0

    def update(self, readings: dict[str, Optional[float]], timestamp: Optional[float] = None) -> None:
        now = time.monotonic() if timestamp is None else timestamp
        fire_now = []
        with self._lock:
            for direction, cm in readings.items():
                if direction not in PAN:
                    continue
                was = beep_pattern(direction, self._readings.get(direction, (None, 0.0))[0])
                self._readings[direction] = (cm, now)
                if was is None and beep_pattern(direction, cm) is not None:
                    fire_now.append(direction)  # new obstacle: beep immediately, don't wait for the tick
        for direction in fire_now:
            self._beep(direction, time.monotonic())

    def _tone(self, freq: float) -> np.ndarray:
        if freq not in self._tones:
            self._tones[freq] = tone(freq, self._beep_sec, self.samplerate)
        return self._tones[freq]

    def _beep(self, direction: str, now: float) -> None:
        with self._lock:
            cm, _ = self._readings.get(direction, (None, 0.0))
            pattern = beep_pattern(direction, cm)
            if pattern is None:
                return
            self._last_beep[direction] = now
        self.beeps += 1
        self._play(self._tone(pattern[1]), PAN[direction], BEEP_VOLUME)

    def tick(self, now: Optional[float] = None) -> None:
        """Beep for each direction whose interval has elapsed (called every ~10 ms)."""
        now = time.monotonic() if now is None else now
        due = []
        with self._lock:
            for direction, (cm, seen) in self._readings.items():
                if now - seen > self.stale_after:
                    continue  # old reading: don't keep beeping on stale data
                pattern = beep_pattern(direction, cm)
                if pattern is not None and now - self._last_beep.get(direction, -1e9) >= pattern[0]:
                    due.append(direction)
        # The most urgent direction (front) wins if several are due at the same moment
        for direction in sorted(due, key=lambda d: d != "front")[:1]:
            self._beep(direction, now)

    def start(self) -> "ProximityBeeper":
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="beeper", daemon=True)
        self._thread.start()
        return self

    def _loop(self) -> None:
        while self._running:
            self.tick()
            time.sleep(0.01)

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
