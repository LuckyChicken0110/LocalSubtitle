"""Run the planned Qwen comparison in an isolated optional evaluation venv.

Run with resources/eval-qwen/Scripts/python.exe. Never uploads local audio.
This text-only experiment does not establish timestamp quality.
"""
import json
import os
from pathlib import Path
import sys
import threading
import time

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "src"))
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import torch
from qwen_asr import Qwen3ASRModel
from local_subtitle.domain import Clip
from local_subtitle.media import extract_audio, probe
from local_subtitle.evaluation import score_sample
from local_subtitle.storage import atomic_write

torch.set_num_threads(4)
target = root / "evaluation/results/qwen-cpu"
target.mkdir(parents=True, exist_ok=True)
started = time.monotonic()
model = Qwen3ASRModel.from_pretrained(str(root / "resources/models/qwen3-asr-0.6b"), dtype=torch.float32,
    device_map="cpu", local_files_only=True, max_inference_batch_size=1, max_new_tokens=512)
report = {"device": "cpu", "dtype": "float32", "threads": 4, "max_new_tokens": 512,
          "load_seconds": time.monotonic() - started, "timestamp_evaluated": False,
          "scope": "single local fixtures; user transcripts unverified; no population accuracy claim", "cases": []}
references = {item["language"]: item["reference"] for item in json.loads(
    (root / "evaluation/results/language-smoke.json").read_text(encoding="utf-8"))}
for name, source, language, code in [
    ("ironman", "test.mp4", "English", "en"),
    ("japanese-short", "test_.mp4", "Japanese", "ja"),
    ("japanese-crying", "test__.mp4", "Japanese", "ja"),
    ("zh-tts", "evaluation/audio/zh-synthetic.wav", "Chinese", "zh"),
    ("ko-fleurs", "evaluation/audio/fleurs-ko-sample.wav", "Korean", "ko"),
    ("singing", "evaluation/results/bgm-smoke/singing.wav", "Chinese", "zh"),
]:
    media = probe(root / source)
    audio = extract_audio(media, Clip(name, 0, media.duration_ms, code, media.audio_tracks[0].index),
                          target / f"{name}.wav", threading.Event())
    started = time.monotonic()
    result = model.transcribe(audio=str(audio), language=language, return_time_stamps=False)
    text = "".join(item.text for item in result)
    item = {"name": name, "language": code, "text": text, "duration_ms": media.duration_ms,
            "seconds": time.monotonic() - started, "reference_verified": code in references and name in ("zh-tts", "ko-fleurs")}
    if item["reference_verified"]:
        item["metrics"] = score_sample(references[code], text)
    report["cases"].append(item)
    atomic_write(target / "report.json", json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(item, ensure_ascii=True), flush=True)
