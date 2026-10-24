"""Probe official Qwen alignment with exact inserted-silence shifts, offline."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
import soundfile as sf

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "src"))
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
from local_subtitle.storage import atomic_write
parser = argparse.ArgumentParser()
parser.add_argument("--language", choices=["zh", "ja", "en", "ko"], default="zh")
parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
args = parser.parse_args()
import torch
from qwen_asr import Qwen3ForcedAligner
torch.set_num_threads(4)
if args.device == "cuda" and not torch.cuda.is_available():
    raise RuntimeError("Requested CUDA is unavailable")
aligner = Qwen3ForcedAligner.from_pretrained(str(root / "resources/models/qwen3-forced-aligner-0.6b"),
    dtype=torch.bfloat16 if args.device == "cuda" else torch.float32, device_map=args.device, local_files_only=True)
source = root / f"evaluation/results/fleurs/{args.language}-qwen-cuda.json"
cases = json.loads(source.read_text(encoding="utf-8"))["cases"]
report = {"device": args.device, "language": args.language,
    "scope": "inserted 2-second silence shift consistency; no independent absolute timing reference",
    "timing_quality_accepted": False, "cases": []}
language = {"zh": "Chinese", "ja": "Japanese", "en": "English", "ko": "Korean"}[args.language]
for case in cases:
    waveform, sr = sf.read(root / f"evaluation/audio/fleurs/{args.language}" / case["file"], dtype="float32")
    assert sr == 16000 and waveform.ndim == 1
    versions = []
    for shift in (0, 2):
        audio = np.pad(waveform, (shift * sr, 0))
        if args.device == "cuda":
            torch.cuda.synchronize()
        started = time.monotonic()
        result = aligner.align(audio=(audio, sr), text=case["text"], language=language)[0]
        if args.device == "cuda":
            torch.cuda.synchronize()
        words = [{"word": item.text, "start": item.start_time, "end": item.end_time} for item in result.items]
        versions.append({"shift_seconds": shift, "seconds": time.monotonic() - started, "words": words,
            "invalid_spans": sum(not (0 <= word["start"] < word["end"] <= len(audio) / sr) for word in words)})
    a, b = versions
    same = [w["word"] for w in a["words"]] == [w["word"] for w in b["words"]]
    errors = [abs(y[key] - x[key] - 2) for x, y in zip(a["words"], b["words"])
              for key in ("start", "end")] if same else []
    report["cases"].append({"id": case["id"], "file": case["file"], "original_text": case["text"],
        "versions": versions, "shift_word_sequence_equal": same,
        "max_shift_error_ms": max(errors) * 1000 if errors else None,
        "median_shift_error_ms": float(np.median(errors)) * 1000 if errors else None})
    atomic_write(root / f"evaluation/results/fleurs/{args.language}-qwen-alignment-{args.device}.json",
                 json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps({"completed": len(report["cases"]), "max_shift_error_ms": report["cases"][-1]["max_shift_error_ms"],
                      "invalid_spans": sum(v["invalid_spans"] for v in versions)}), flush=True)
