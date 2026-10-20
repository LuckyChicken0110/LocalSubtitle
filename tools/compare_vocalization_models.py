"""Exploratory local comparison; model-card outputs are not ground truth."""
from pathlib import Path
import json
import threading
import time
from local_subtitle.recognition.pipeline import run_worker
from local_subtitle.storage import atomic_write

root = Path(__file__).resolve().parents[1]
results = []
for profile in ["whisper-small", "anime-whisper-int8"]:
    for name, language, source in [
        ("breathing", "ja", root / "evaluation/audio/esc50/1-18631-A-23.wav"),
        ("laughing", "ja", root / "evaluation/audio/esc50/1-1791-A-26.wav"),
        ("scream", "ja", root / "evaluation/audio/ja-anime/sample_1340.wav"),
        ("excited", "ja", root / "evaluation/audio/ja-anime/sample_1661.wav"),
        ("elongated", "ja", root / "evaluation/audio/ja-anime/sample_1768.wav"),
    ]:
        started = time.monotonic()
        try:
            cues = run_worker({"audio": str(source), "model_path": str(root / "resources/models" / profile),
                               "device": "cpu", "language": language,
                               "alignment_model_path": str(root / "resources/models/whisper-small") if profile == "anime-whisper-int8" else ""}, threading.Event())
            result = {"profile": profile, "sample": name, "seconds": time.monotonic() - started, "cues": cues}
        except Exception as exc:
            result = {"profile": profile, "sample": name, "error": str(exc)}
        results.append(result)
        print(json.dumps(result, ensure_ascii=True), flush=True)
        atomic_write(root / "evaluation/results/vocalization-comparison.json", json.dumps({"reference_status": "event category known; text not independently annotated", "results": results}, ensure_ascii=False, indent=2))
