"""Independent scripted vocalization fixtures; prompt CER is diagnostic only."""
import argparse
import json
from pathlib import Path
import sys
import threading
import time

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "src"))
from local_subtitle.evaluation import score_sample
from local_subtitle.storage import atomic_write
from local_subtitle.media import probe

parser = argparse.ArgumentParser()
parser.add_argument("--engine", choices=["small", "anime", "qwen"], required=True)
args = parser.parse_args()
corpus = root / "evaluation/audio/jnv/JNV"
phrases = dict(line.strip().split("|", 1) for line in (corpus / "phrases.txt").read_text(encoding="utf-8").splitlines() if "|" in line)
target = root / "evaluation/results/jnv"
target.mkdir(parents=True, exist_ok=True)
report = {"engine": args.engine, "source": "JNV v3; Xin, Takamichi, Saruwatari; CC BY-SA 4.0",
          "reference_kind": "corpus-designated phrase; not a new phonetic audit of repetitions or lengthening",
          "scope": "12 selected scripted nonverbal utterances from two speakers; not population quality acceptance", "cases": []}
if args.engine == "qwen":
    import os
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    from qwen_asr import Qwen3ASRModel
    torch.set_num_threads(4)
    engine = Qwen3ASRModel.from_pretrained(str(root / "resources/models/qwen3-asr-0.6b"), dtype=torch.float32,
        device_map="cpu", local_files_only=True, max_inference_batch_size=1, max_new_tokens=128)
else:
    from local_subtitle.recognition.pipeline import run_worker

for audio in sorted(corpus.glob("*/*.wav")):
    key = audio.stem.split("_", 1)[1]
    reference = phrases[key]
    started = time.monotonic()
    if args.engine == "qwen":
        text = "".join(item.text for item in engine.transcribe(audio=str(audio), language="Japanese", return_time_stamps=False))
        results = []
    else:
        baseline = root / "resources/models/whisper-small"
        request = {"audio": str(audio), "model_path": str(baseline), "language": "ja", "device": "cpu",
                   "event_model_path": str(root / "resources/models/audio-events")}
        if args.engine == "anime":
            request.update(model_path=str(root / "resources/models/anime-whisper-int8"), alignment_model_path=str(baseline))
        results = run_worker(request, threading.Event())
        text = "".join(item["text"] for item in results)
    case = {"id": audio.stem, "reference": reference, "text": text, "seconds": time.monotonic() - started,
            "duration_ms": probe(audio).duration_ms, "has_text": bool(text.strip()), "metrics": score_sample(reference, text),
            "exclude_candidates": sum(r.get("audio_event", {}).get("action") == "exclude_candidate" for r in results), "results": results}
    report["cases"].append(case)
    report["text_emission_fraction"] = sum(c["has_text"] for c in report["cases"]) / len(report["cases"])
    report["mean_raw_prompt_cer"] = sum(c["metrics"]["cer"] for c in report["cases"]) / len(report["cases"])
    atomic_write(target / f"{args.engine}.json", json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps({k: v for k, v in case.items() if k != "results"}, ensure_ascii=True), flush=True)
