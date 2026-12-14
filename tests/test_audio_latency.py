"""Tests for the low-latency audio path: silence trimming, phrase cache, proximity beeps, clip engine."""

from __future__ import annotations

from pathlib import Path
import sys
import threading
import time
import wave

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from voice.audio_output import PlayHandle, to_stereo  # noqa: E402
from voice.earcons import ProximityBeeper, beep_pattern  # noqa: E402
from voice.phrase_cache import PhraseCache, trim_silence  # noqa: E402
from voice.tts_engine import ClipSpeechEngine, ConsoleEngine  # noqa: E402

SR = 22050


def speechlike(*parts: tuple[str, float]) -> np.ndarray:
    """('s', sec) = silence, ('v', sec) = 'voice' (a tone)."""
    out = []
    for kind, sec in parts:
        n = int(sec * SR)
        out.append(np.zeros(n, np.float32) if kind == "s"
                   else 0.5 * np.sin(np.linspace(0, 2 * np.pi * 300 * sec, n)).astype(np.float32))
    return np.concatenate(out)


def write_wav(path: str, audio: np.ndarray) -> None:
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((audio * 32767).astype(np.int16).tobytes())


def test_trim_silence_removes_padding_and_long_pauses():
    # SAPI-like clip: 0.1 s lead, "Stop.", 0.64 s pause, "Obstacle ...", 0.5 s tail
    audio = speechlike(("s", 0.1), ("v", 0.3), ("s", 0.64), ("v", 1.2), ("s", 0.5))
    trimmed = trim_silence(audio, SR, max_pause=0.15)
    assert abs(len(trimmed) / SR - (0.3 + 0.15 + 1.2 + 0.04)) < 0.05  # 2.74 s -> ~1.69 s
    assert len(trim_silence(np.zeros(SR, np.float32), SR)) == 0


def test_phrase_cache_renders_once_and_reuses_files(tmp_path):
    renders = []

    def render(text, path, rate):
        renders.append((text, rate))
        write_wav(path, speechlike(("s", 0.3), ("v", 0.5), ("s", 0.5)))

    cache = PhraseCache(render, voice_id="test-voice", cache_dir=tmp_path)
    assert cache.warm([("Stop. Obstacle, 40 centimetres.", 250), ("Camera connected.", 190)]) == 2
    clip = cache.get("Stop. Obstacle, 40 centimetres.", 250)
    assert clip is not None and abs(len(clip) / SR - 0.54) < 0.05  # padding removed
    assert cache.get("Stop. Obstacle, 40 centimetres.", 190) is None  # rate is part of the key
    assert cache.get("Person ahead.", 190) is None  # not in vocabulary -> live speech

    again = PhraseCache(render, voice_id="test-voice", cache_dir=tmp_path)
    again.warm([("Camera connected.", 190)])
    assert len(renders) == 2  # second run loads from disk, no re-rendering


def test_beep_patterns_speed_up_when_closer():
    far, mid, near = beep_pattern("front", 100), beep_pattern("front", 45), beep_pattern("front", 20)
    assert far[0] > mid[0] > near[0]  # interval shrinks
    assert far[1] < mid[1] < near[1]  # pitch rises
    assert beep_pattern("front", 150) is None
    assert beep_pattern("left", 80) is None and beep_pattern("left", 30) is not None
    assert beep_pattern("front", None) is None  # out of range = clear


def test_beeper_reacts_immediately_and_pans_by_direction():
    played = []
    beeper = ProximityBeeper(lambda samples, pan, vol: played.append(pan))
    t = time.monotonic()
    beeper.update({"front": 40.0, "left": None}, t)
    assert played == [0.0]  # beep fired on the reading itself, no waiting for a tick
    beeper.update({"left": 30.0}, t)
    assert played == [0.0, -1.0]  # left ear
    beeper.tick(t + 0.1)
    assert len(played) == 2  # 0.25 s interval not yet elapsed
    beeper.tick(t + 0.3)
    assert played[-1] == 0.0  # front wins when several are due
    beeper.update({"front": None, "left": None}, t + 0.4)
    n = len(played)
    beeper.tick(t + 1.0)
    assert len(played) == n  # obstacle gone -> silence
    beeper.update({"front": 40.0}, t + 1.0)
    beeper.tick(t + 1.0 + 3.0)  # reading is stale (no new data for 3 s) -> stop beeping
    assert len(played) == n + 1


class FakeMixer:
    def __init__(self, seconds_per_clip: float = 0.3) -> None:
        self.seconds = seconds_per_clip
        self.current: PlayHandle | None = None
        self.played = 0

    def play(self, samples, channel="speech", pan=0.0, volume=1.0):
        handle = PlayHandle()
        self.current = handle
        self.played += 1
        threading.Timer(self.seconds, handle.done.set).start()
        return handle

    def stop(self, channel="speech"):
        if self.current is not None:
            self.current.stopped = True
            self.current.done.set()


class FakeCache:
    def __init__(self, texts):
        self.texts = set(texts)

    def get(self, text, rate):
        return np.zeros(10, np.float32) if text in self.texts else None


def test_clip_engine_uses_clips_falls_back_to_live_and_can_be_interrupted():
    live = ConsoleEngine(printer=None)
    live.volume, live.rate = 1.0, 190
    mixer = FakeMixer()
    engine = ClipSpeechEngine(live, mixer, FakeCache({"Stop. Obstacle, 40 centimetres."}))

    t0 = time.monotonic()
    assert engine.speak("Stop. Obstacle, 40 centimetres.", rate=250) is True
    assert 0.25 < time.monotonic() - t0 < 0.5 and mixer.played == 1
    assert engine.speak("Person ahead.") is True and live.spoken == ["Person ahead."]  # live fallback
    assert (engine.clip_hits, engine.live_fallbacks) == (2 - 1, 1)

    stop = threading.Event()
    threading.Timer(0.1, stop.set).start()
    t0 = time.monotonic()
    assert engine.speak("Stop. Obstacle, 40 centimetres.", should_stop=stop.is_set) is False
    assert time.monotonic() - t0 < 0.2  # stopped within one poll, not after the clip


def test_to_stereo_panning():
    s = to_stereo(np.ones(4, np.float32), pan=-1.0)
    assert s.shape == (4, 2) and s[0, 0] == 1.0 and s[0, 1] == 0.0
