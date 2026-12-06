"""Exploratory classifier evaluation. Never modifies user audio or subtitles."""
from pathlib import Path
import json
from faster_whisper.audio import decode_audio
from local_subtitle.recognition.audio_events import EventClassifier
from local_subtitle.storage import atomic_write

root = Path(__file__).resolve().parents[1]
classifier = EventClassifier(root / "resources/models/audio-events")
results = []
for name, category in [("1-18631-A-23.wav", "breathing"), ("1-1791-A-26.wav", "laughing"),
                       ("1-155858-A-25.wav", "footsteps"), ("1-17150-A-12.wav", "crackling_fire")]:
    waveform = decode_audio(str(root / "evaluation/audio/esc50" / name), sampling_rate=16000)
    result = {"file": name, "reference_category": category, **classifier.classify(waveform)}
    print(json.dumps(result), flush=True)
    results.append(result)
user_audio = decode_audio(str(root / "test.mp4"), sampling_rate=16000)
windows = []
for start in range(0, len(user_audio), 4 * 16000):
    result = {"start_ms": start // 16, "end_ms": min(start + 8 * 16000, len(user_audio)) // 16,
              **classifier.classify(user_audio[start:start + 8 * 16000])}
    print(json.dumps(result), flush=True)
    windows.append(result)
atomic_write(root / "evaluation/results/event-classifier.json", json.dumps({"esc50": results, "user_windows": windows}, ensure_ascii=False, indent=2))
