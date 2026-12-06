"""Functional language smoke tests, not representative accuracy estimates."""
import json
from pathlib import Path
import threading
from local_subtitle.evaluation import score_sample
from local_subtitle.recognition.pipeline import run_worker
from local_subtitle.storage import atomic_write

root = Path(__file__).resolve().parents[1]
korean = json.loads((root / "evaluation/audio/fleurs-ko-reference.json").read_text(encoding="utf-8"))
samples = [
    ("ko", "fleurs-ko-sample.wav", korean["raw_transcription"], "Google FLEURS provided transcript, CC BY 4.0; first test item only"),
    ("zh", "zh-synthetic.wav", "你好，欢迎使用本地字幕工具。这里可以裁切视频，并且生成带有时间轴的中文字幕。", "Locally generated Windows Huihui TTS; synthetic functional fixture"),
]
results = []
for language, filename, reference, provenance in samples:
    cues = run_worker({"audio": str(root / "evaluation/audio" / filename), "model_path": str(root / "resources/models/whisper-small"),
                       "device": "cpu", "language": language}, threading.Event())
    text = "".join(c["text"] for c in cues)
    result = {"language": language, "text": text, "reference": reference, "provenance": provenance,
              "metrics": score_sample(reference, text), "quality_status": "single fixture, not a general accuracy claim"}
    print(json.dumps(result, ensure_ascii=True), flush=True)
    results.append(result)
atomic_write(root / "evaluation/results/language-smoke.json", json.dumps(results, ensure_ascii=False, indent=2))
