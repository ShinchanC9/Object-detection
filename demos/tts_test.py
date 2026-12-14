"""Task 1: speech-engine pronunciation, clarity and latency test (Member 4).

Speaks sample sentences of every announcement type through the real pyttsx3
engine and measures, per sentence:
  * startup overhead: time from speak() to the engine being busy (audio starting)
  * total speaking time and effective words per minute
Then checks interruption latency (how fast an urgent alert can cut in).

Usage:
    python demos/tts_test.py                    # default rate/volume from config.py
    python demos/tts_test.py --rate 150 --volume 0.8 --voice Zira
    python demos/tts_test.py --list-voices
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys
import threading
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import REPORTS_DIR, TTS_RATE, TTS_URGENT_RATE, TTS_VOICE, TTS_VOLUME  # noqa: E402
from voice.tts_engine import Pyttsx3Engine  # noqa: E402

SAMPLE_SENTENCES = {
    "obstacle_critical": "Stop. Obstacle, 40 centimetres.",
    "obstacle_warning": "Obstacle ahead, 1.2 metres.",
    "object_single": "Person ahead, 2 metres.",
    "object_group": "Two chairs on your left.",
    "hazard": "Car on your right.",
    "ocr_sign": "Computer Science Department. Second floor, Block B.",
    "ocr_room": "Room C S 204. A I and Robotics Lab.",
    "ocr_notice": "Final Year Project Review is scheduled on 18 December at 10:30 AM in Seminar Hall.",
    "status": "Camera connected.",
    "warning": "Distance sensor not responding. Walk carefully.",
}


def compare_clips(engine: Pyttsx3Engine, rows: list[dict]) -> tuple[list[dict], dict]:
    """Same fixed sentences played as pre-rendered, silence-trimmed clips (what the app does)."""
    from voice.alert_manager import AlertManager, Priority
    from voice.announcer import Announcer
    from voice.audio_output import create_mixer
    from voice.phrase_cache import PhraseCache
    from voice.tts_engine import ClipSpeechEngine

    mixer = create_mixer()
    if mixer is None:
        return [], {"available": False}
    try:
        cache = PhraseCache(engine.render_to_file, voice_id=engine.voice_id, samplerate=mixer.samplerate)
        vocab = Announcer(AlertManager(engine)).phrase_vocabulary()
        t0 = time.perf_counter()
        count = cache.warm([(t, TTS_URGENT_RATE if p == Priority.CRITICAL else engine.rate) for t, p in vocab])
        warm_s = time.perf_counter() - t0
        clips = ClipSpeechEngine(engine, mixer, cache)
        out = []
        print(f"\nPre-rendered clips: {count} phrases ready in {warm_s:.2f}s, "
              f"{mixer.host_api} output latency {mixer.latency_ms} ms")
        for row in rows:
            rate = TTS_URGENT_RATE if row["type"] == "obstacle_critical" else engine.rate
            if cache.get(row["text"], rate) is None:
                continue
            t0 = time.perf_counter()
            clips.speak(row["text"], rate=rate)
            clip_s = time.perf_counter() - t0
            out.append({"type": row["type"], "live_seconds": row["seconds"], "clip_seconds": round(clip_s, 3)})
            print(f"{row['type']:18s} live {row['seconds']:5.2f}s -> clip {clip_s:5.2f}s | {row['text']}")
        return out, {"available": True, "host_api": mixer.host_api, "output_latency_ms": mixer.latency_ms,
                     "clips_ready": count, "warm_seconds": round(warm_s, 2)}
    finally:
        mixer.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rate", type=int, default=TTS_RATE)
    parser.add_argument("--volume", type=float, default=TTS_VOLUME)
    parser.add_argument("--voice", default=TTS_VOICE)
    parser.add_argument("--list-voices", action="store_true")
    parser.add_argument("--output", default=str(REPORTS_DIR / "tts_latency.json"))
    args = parser.parse_args()

    t0 = time.perf_counter()
    engine = Pyttsx3Engine(rate=args.rate, volume=args.volume, voice=args.voice)
    init_ms = (time.perf_counter() - t0) * 1000
    print(f"Engine initialised in {init_ms:.0f} ms. Voices: {engine.voices}")
    if args.list_voices:
        engine.close()
        return 0

    rows = []
    try:
        for name, sentence in SAMPLE_SENTENCES.items():
            words = len(sentence.split())
            t0 = time.perf_counter()
            # CRITICAL alerts use the faster urgent rate, exactly as AlertManager does
            completed = engine.speak(sentence, rate=TTS_URGENT_RATE if name == "obstacle_critical" else None)
            total = time.perf_counter() - t0
            wpm = words / total * 60 if total > 0 else 0
            rows.append({"type": name, "text": sentence, "words": words,
                         "seconds": round(total, 3), "effective_wpm": round(wpm), "completed": completed})
            print(f"{name:18s} {total:5.2f}s  {wpm:4.0f} wpm  | {sentence}")

        # Interruption latency: start a long sentence, interrupt after 1 s
        long_text = SAMPLE_SENTENCES["ocr_notice"] + " " + SAMPLE_SENTENCES["ocr_sign"]
        result: dict = {}

        def talk() -> None:
            result["completed"] = engine.speak(long_text)
            result["end"] = time.perf_counter()

        th = threading.Thread(target=talk)
        th.start()
        time.sleep(1.0)
        t_int = time.perf_counter()
        engine.interrupt()
        th.join()
        interrupt_ms = (result["end"] - t_int) * 1000
        print(f"Interrupt latency: {interrupt_ms:.0f} ms (completed={result['completed']})")
        t0 = time.perf_counter()
        engine.speak(SAMPLE_SENTENCES["obstacle_critical"], rate=TTS_URGENT_RATE)
        after_ms = (time.perf_counter() - t0) * 1000

        clip_rows, audio_info = compare_clips(engine, rows)
    finally:
        engine.close()

    seconds = [r["seconds"] for r in rows]
    report = {
        "rate_setting_wpm": args.rate,
        "urgent_rate_wpm": TTS_URGENT_RATE,
        "volume": args.volume,
        "voice": args.voice or "system default",
        "engine_init_ms": round(init_ms),
        "sentences": rows,
        "mean_seconds": round(statistics.mean(seconds), 3),
        "critical_alert_seconds": next(r["seconds"] for r in rows if r["type"] == "obstacle_critical"),
        "interrupt_latency_ms": round(interrupt_ms),
        "urgent_alert_after_interrupt_ms": round(after_ms),
        "low_latency_audio": audio_info,
        "pre_rendered_clips": clip_rows,
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
