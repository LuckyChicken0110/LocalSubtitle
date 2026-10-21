"""Local overlap experiment; synthetic mixing is not a natural-film benchmark."""
import json
from pathlib import Path
import threading
import wave
import numpy as np
from faster_whisper.audio import decode_audio
from local_subtitle.recognition.pipeline import run_worker
from local_subtitle.storage import atomic_write

root = Path(__file__).resolve().parents[1]
target = root / "evaluation/results/bgm-smoke"
target.mkdir(parents=True, exist_ok=True)
speech = decode_audio(str(root / "evaluation/audio/zh-synthetic.wav"), sampling_rate=16000)
song = decode_audio(str(root / "evaluation/audio/daisy-bell.ogg"), sampling_rate=16000)[20 * 16000:]
song = np.resize(song, len(speech))

def rms_normalize(signal):
    return signal * (.1 / max(float(np.sqrt(np.mean(signal ** 2))), 1e-6))

speech, song = rms_normalize(speech), rms_normalize(song)
report = {"scope": "Chinese synthetic speech mixed with historical English singing; heuristic diagnostic, not independent quality acceptance", "cases": []}
for name, audio in [("speech", speech), ("singing", song), ("speech-song-minus6db", speech + .5 * song), ("speech-song-equal-rms", speech + song)]:
    path = target / f"{name}.wav"
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(16000)
        output.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
    results = run_worker({"audio": str(path), "model_path": str(root / "resources/models/whisper-small"),
                          "language": "zh", "device": "cpu", "event_model_path": str(root / "resources/models/audio-events")}, threading.Event())
    report["cases"].append({"name": name, "results": results,
                            "excluded_candidates": sum(r.get("audio_event", {}).get("action") == "exclude_candidate" for r in results)})
    atomic_write(target / "report.json", json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps({"case": name, "cues": len(results), "excluded_candidates": report["cases"][-1]["excluded_candidates"]}), flush=True)
