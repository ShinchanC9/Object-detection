"""Low-latency audio output: a tiny software mixer on one ``sounddevice`` stream.

On Windows it uses WASAPI at the device's native rate (measured ~22 ms output latency,
vs ~93 ms with the default MME driver), falling back to the default device.

Two independent channels are mixed in real time:
* ``speech``: pre-rendered phrase clips (``voice/phrase_cache.py``)
* ``beep``:   proximity beeps (``voice/earcons.py``)

So a beep never cuts off a spoken warning, and vice versa. Playback starts at the
next audio block (about 10-20 ms), and stopping is just as fast. Live SAPI
speech (OCR text) plays through Windows separately; Windows mixes it with this stream.
"""

from __future__ import annotations

import threading
from typing import Optional

import numpy as np

from config import AUDIO_SAMPLE_RATE


class PlayHandle:
    """Returned by ``AudioMixer.play``: wait for the sound or check whether it was stopped."""

    def __init__(self) -> None:
        self.done = threading.Event()
        self.stopped = False

    def wait(self, timeout: Optional[float] = None) -> bool:
        return self.done.wait(timeout)


def to_stereo(samples: np.ndarray, pan: float = 0.0, volume: float = 1.0) -> np.ndarray:
    """Mono/stereo float array -> float32 (n, 2). ``pan``: -1 = left, 0 = centre, +1 = right."""
    samples = np.asarray(samples, dtype=np.float32)
    if samples.ndim == 2 and samples.shape[1] == 2:
        return samples * volume
    mono = samples.reshape(-1)
    left = mono * volume * min(1.0, 1.0 - pan)
    right = mono * volume * min(1.0, 1.0 + pan)
    return np.stack([left, right], axis=1).astype(np.float32)


class AudioMixer:
    CHANNELS = ("speech", "beep")

    def __init__(self, samplerate: Optional[int] = None, blocksize: int = 256, prefer_wasapi: bool = True) -> None:
        import sounddevice as sd  # optional dependency

        self._lock = threading.Lock()
        self._playing: dict[str, tuple[np.ndarray, int, PlayHandle]] = {}
        attempts: list[tuple[Optional[int], int]] = []
        if prefer_wasapi:
            wasapi = _wasapi_output(sd)
            if wasapi is not None:
                attempts.append((wasapi, samplerate or int(sd.query_devices(wasapi)["default_samplerate"])))
        attempts.append((None, samplerate or AUDIO_SAMPLE_RATE))
        error: Optional[Exception] = None
        for device, rate in attempts:
            try:
                stream = sd.OutputStream(
                    device=device, samplerate=rate, channels=2, dtype="float32",
                    blocksize=blocksize, latency="low", callback=self._callback,
                )
                stream.start()
            except Exception as exc:  # noqa: BLE001 - try the next option
                error = exc
                continue
            self._stream, self.samplerate = stream, rate
            self.host_api = sd.query_hostapis(sd.query_devices(stream.device)["hostapi"])["name"]
            self.latency_ms = round(stream.latency * 1000.0, 1)
            return
        raise RuntimeError(f"no usable audio output: {error}")

    def _callback(self, outdata, frames, time_info, status) -> None:  # audio thread: keep it cheap
        mix = np.zeros((frames, 2), dtype=np.float32)
        with self._lock:
            for name in list(self._playing):
                buf, pos, handle = self._playing[name]
                chunk = buf[pos : pos + frames]
                mix[: len(chunk)] += chunk
                pos += frames
                if pos >= len(buf):
                    del self._playing[name]
                    handle.done.set()
                else:
                    self._playing[name] = (buf, pos, handle)
        np.clip(mix, -1.0, 1.0, out=outdata)

    def play(self, samples: np.ndarray, channel: str = "speech", pan: float = 0.0, volume: float = 1.0) -> PlayHandle:
        """Start ``samples`` (at ``self.samplerate``) on ``channel``, replacing what was playing there."""
        handle = PlayHandle()
        stereo = to_stereo(samples, pan, volume)
        with self._lock:
            previous = self._playing.pop(channel, None)
            if len(stereo):
                self._playing[channel] = (stereo, 0, handle)
            else:
                handle.done.set()
        if previous is not None:
            previous[2].stopped = True
            previous[2].done.set()
        return handle

    def stop(self, channel: str = "speech") -> None:
        with self._lock:
            previous = self._playing.pop(channel, None)
        if previous is not None:
            previous[2].stopped = True
            previous[2].done.set()

    def is_playing(self, channel: str = "speech") -> bool:
        with self._lock:
            return channel in self._playing

    def close(self) -> None:
        for channel in self.CHANNELS:
            self.stop(channel)
        try:
            self._stream.stop()
            self._stream.close()
        except Exception:  # noqa: BLE001
            pass


def _wasapi_output(sd) -> Optional[int]:
    for api in sd.query_hostapis():
        if "WASAPI" in api["name"] and api.get("default_output_device", -1) >= 0:
            return int(api["default_output_device"])
    return None


def create_mixer() -> Optional[AudioMixer]:
    """AudioMixer, or None if sounddevice / an output device isn't available."""
    try:
        return AudioMixer()
    except Exception as exc:  # noqa: BLE001
        print(f"[AUDIO] Low-latency audio unavailable ({exc}); using speech only.")
        return None
