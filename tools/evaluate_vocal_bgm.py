"""Held-out mixtures to check whether the environment rule harms vocalizations."""
import json
from pathlib import Path
import threading
import wave
import numpy as np
from faster_whisper.audio import decode_audio
from local_subtitle.recognition.pipeline import run_worker
from local_subtitle.storage import atomic_write

root = Path(__file__).resolve().parents[1]
target = root / "evaluation/results/vocal-bgm"
target.mkdir(parents=True, exist_ok=True)
song = decode_audio(str(root / "evaluation/audio/daisy-bell.ogg"), sampling_rate=16000)[20 * 16000:]
report = {"scope": "Scripted JNV vocalizations plus historical singing at -6dB RMS; synthetic mixtures, not natural-film quality acceptance", "cases": []}
for speaker in ("F1", "M2"):
    for key in ("happy_00_R", "sad_01_R", "sad_05_R", "fear_03_R"):
        source = root / f"evaluation/audio/jnv/JNV/{speaker}/{speaker}_{key}.wav"
        vocal = decode_audio(str(source), sampling_rate=16000)
        background = np.resize(song, len(vocal))
        vocal *= .1 / max(float(np.sqrt(np.mean(vocal ** 2))), 1e-6)
        background *= .05 / max(float(np.sqrt(np.mean(background ** 2))), 1e-6)
        audio = target / source.name
        with wave.open(str(audio), "wb") as output:
            output.setnchannels(1)
            output.setsampwidth(2)
            output.setframerate(16000)
            output.writeframes((np.clip(vocal + background, -1, 1) * 32767).astype("<i2").tobytes())
        results = run_worker({"audio": str(audio), "model_path": str(root / "resources/models/whisper-small"),
            "event_model_path": str(root / "resources/models/audio-events"), "language": "ja", "device": "cpu"}, threading.Event())
        item = {"id": source.stem, "text": "".join(r["text"] for r in results), "results": results,
                "excluded_candidates": sum(r.get("audio_event", {}).get("action") == "exclude_candidate" for r in results),
                "joint_environment_candidates": sum(bool(r.get("audio_event", {}).get("joint_environment_candidate")) for r in results)}
        report["cases"].append(item)
        atomic_write(target / "report.json", json.dumps(report, ensure_ascii=False, indent=2))
        print(json.dumps({k: v for k, v in item.items() if k != "results"}, ensure_ascii=True), flush=True)
