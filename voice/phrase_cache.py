"""Pre-rendered phrase clips: removes SAPI's ~1 s start/end padding from fixed sentences.

The system's fixed vocabulary (obstacle warnings for every distance step, status
messages) is about 35 sentences. Each is rendered once with the same voice to a
WAV file in ``.cache/phrases/`` (about 25 ms per phrase), trimmed, and kept in memory:
* leading/trailing silence removed;
* long pauses inside the sentence (e.g. after "Stop.") shortened to ``CLIP_MAX_PAUSE_SEC``.

At runtime a matching sentence plays from memory: it starts in about 20 ms instead of SAPI's
~1 s, and is shorter. Anything not in the cache (object sentences, OCR text) is spoken live.
"""

from __future__ import annotations

import hashlib
import threading
import wave
from pathlib import Path
from typing import Callable, Iterable, Optional

import numpy as np

from config import AUDIO_SAMPLE_RATE, CLIP_MAX_PAUSE_SEC, PHRASE_CACHE_DIR

RenderFn = Callable[[str, str, int], None]  # (text, wav_path, rate_wpm)

SILENCE_THRESHOLD = 0.01  # |amplitude| below this counts as silence
_FRAME_SEC = 0.01


def load_wav(path: Path, samplerate: int = AUDIO_SAMPLE_RATE) -> np.ndarray:
    """Read a 16-bit PCM WAV as mono float32 resampled to ``samplerate``."""
    with wave.open(str(path), "rb") as w:
        sr, channels, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if width != 2:
        raise ValueError(f"{path}: expected 16-bit PCM, got {width * 8}-bit")
    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    if sr != samplerate and len(audio):
        n = int(round(len(audio) * samplerate / sr))
        audio = np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio).astype(np.float32)
    return audio


def trim_silence(audio: np.ndarray, samplerate: int = AUDIO_SAMPLE_RATE,
                 max_pause: float = CLIP_MAX_PAUSE_SEC, pad: float = 0.02) -> np.ndarray:
    """Remove leading/trailing silence and shorten internal pauses to ``max_pause`` seconds."""
    loud = np.flatnonzero(np.abs(audio) > SILENCE_THRESHOLD)
    if len(loud) == 0:
        return audio[:0]
    pad_n = int(pad * samplerate)
    audio = audio[max(0, loud[0] - pad_n) : loud[-1] + pad_n]
    frame = max(1, int(_FRAME_SEC * samplerate))
    n_frames = len(audio) // frame
    if n_frames == 0:
        return audio
    peaks = np.abs(audio[: n_frames * frame]).reshape(n_frames, frame).max(axis=1)
    keep = np.ones(n_frames, dtype=bool)
    max_quiet = max(1, int(max_pause / _FRAME_SEC))
    run = 0
    for i, quiet in enumerate(peaks < SILENCE_THRESHOLD):
        run = run + 1 if quiet else 0
        if run > max_quiet:
            keep[i] = False
    pieces = audio[: n_frames * frame].reshape(n_frames, frame)[keep].reshape(-1)
    return np.concatenate([pieces, audio[n_frames * frame :]]).astype(np.float32)


class PhraseCache:
    def __init__(self, render: RenderFn, voice_id: str = "default",
                 cache_dir: Path = PHRASE_CACHE_DIR, samplerate: int = AUDIO_SAMPLE_RATE) -> None:
        self.render = render
        self.voice_id = voice_id
        self.cache_dir = Path(cache_dir)
        self.samplerate = samplerate
        self._clips: dict[tuple[str, int], np.ndarray] = {}
        self._lock = threading.Lock()
        self.errors: list[str] = []

    def _path(self, text: str, rate: int) -> Path:
        digest = hashlib.sha1(f"{self.voice_id}|{rate}|{text}".encode("utf-8")).hexdigest()[:16]
        return self.cache_dir / f"{digest}.wav"

    def get(self, text: str, rate: int) -> Optional[np.ndarray]:
        with self._lock:
            return self._clips.get((text, int(rate)))

    def __len__(self) -> int:
        return len(self._clips)

    def warm(self, phrases: Iterable[tuple[str, int]]) -> int:
        """Render missing clips to disk and load all into memory. Returns clips ready."""
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        for text, rate in phrases:
            path = self._path(text, int(rate))
            try:
                if not path.exists() or path.stat().st_size < 1000:
                    self.render(text, str(path), int(rate))
                clip = trim_silence(load_wav(path, self.samplerate), self.samplerate)
                if len(clip):
                    with self._lock:
                        self._clips[(text, int(rate))] = clip
            except Exception as exc:  # noqa: BLE001 - one bad clip must not stop the rest
                self.errors.append(f"{text!r}: {exc}")
        return len(self._clips)

    def warm_in_background(self, phrases: Iterable[tuple[str, int]],
                           on_done: Optional[Callable[[int], None]] = None) -> threading.Thread:
        phrases = list(phrases)

        def run() -> None:
            count = self.warm(phrases)
            if on_done is not None:
                on_done(count)

        thread = threading.Thread(target=run, name="phrase-cache", daemon=True)
        thread.start()
        return thread
