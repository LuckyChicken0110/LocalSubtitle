"""Measure actual ASR text pollution on local ESC-50 event fixtures."""
import json
from pathlib import Path
import threading
from local_subtitle.domain import Clip
from local_subtitle.media import probe
from local_subtitle.recognition.pipeline import run_worker, map_results
from local_subtitle.storage import atomic_write
from local_subtitle.timeline import render_srt

root = Path(__file__).resolve().parents[1]
cases = []
for name, category in [("1-155858-A-25.wav", "footsteps"), ("1-17150-A-12.wav", "crackling_fire"),
                       ("1-18631-A-23.wav", "breath"), ("1-1791-A-26.wav", "laugh")]:
    audio = root / "evaluation/audio/esc50" / name
    duration = probe(audio).duration_ms
    results = run_worker({"audio": str(audio), "model_path": str(root / "resources/models/whisper-small"),
        "event_model_path": str(root / "resources/models/audio-events"), "language": "ja", "device": "cpu"}, threading.Event())
    cues = map_results(Clip(name, 0, duration, "ja", 0), results, "conservative")
    cases.append({"file": name, "category": category, "results": results, "conservative_srt": render_srt(cues)})
    atomic_write(root / "evaluation/results/non-speech.json", json.dumps({"license": "ESC-50 CC BY-NC 3.0; recordings not redistributed",
        "scope": "Four labeled local event fixtures; phonetic references unavailable for breath/laugh", "cases": cases}, ensure_ascii=False, indent=2))
    print(json.dumps({"category": category, "text": "".join(r["text"] for r in results), "exported_cues": sum(bool(c.text) and not c.excluded for c in cues)}, ensure_ascii=True), flush=True)
