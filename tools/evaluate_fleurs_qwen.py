"""Text-only FLEURS comparison in the isolated optional Qwen environment.

Does not establish subtitle alignment or vocalization accuracy. Never uploads audio.
"""
import argparse
import json
import os
from pathlib import Path
import re
import sys
import time

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "src"))
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
from local_subtitle.evaluation import score_sample
from local_subtitle.storage import atomic_write

parser = argparse.ArgumentParser()
parser.add_argument("--language", choices=["zh", "ja", "en", "ko"], required=True)
parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
args = parser.parse_args()
import torch
from qwen_asr import Qwen3ASRModel

if args.device == "cuda" and not torch.cuda.is_available():
    raise RuntimeError("CUDA requested but unavailable; no silent CPU fallback")
torch.set_num_threads(4)
dtype = torch.float32 if args.device == "cpu" else torch.bfloat16
started = time.monotonic()
model = Qwen3ASRModel.from_pretrained(str(root / "resources/models/qwen3-asr-0.6b"),
    dtype=dtype, device_map=args.device, local_files_only=True, max_inference_batch_size=1,
    max_new_tokens=512)
folder = root / "evaluation/audio/fleurs" / args.language
metadata = json.loads((folder / "samples.json").read_text(encoding="utf-8"))
report = {"language": args.language, "engine": "qwen", "device": args.device,
    "torch": torch.__version__, "dtype": str(dtype), "source_revision": metadata["revision"],
    "load_seconds": time.monotonic() - started, "timestamp_evaluated": False,
    "device_name": torch.cuda.get_device_name(0) if args.device == "cuda" else "CPU",
    "scope": "First ten test rows; read speech; text only; not animation or vocalization acceptance", "cases": []}
language = {"zh": "Chinese", "ja": "Japanese", "en": "English", "ko": "Korean"}[args.language]
for row in metadata["samples"]:
    if args.device == "cuda":
        torch.cuda.synchronize()
    started = time.monotonic()
    result = model.transcribe(audio=str(folder / row["file"]), language=language, return_time_stamps=False)
    if args.device == "cuda":
        torch.cuda.synchronize()
    text = "".join(item.text for item in result)
    report["cases"].append({"id": row["id"], "file": row["file"], "reference": row["raw_transcription"],
        "text": text, "seconds": time.monotonic() - started, "metrics": score_sample(row["raw_transcription"], text)})
    counts = [len(re.sub(r"\s", "", case["reference"])) for case in report["cases"]]
    report["micro_raw_cer"] = sum(round(case["metrics"]["cer"] * count)
        for case, count in zip(report["cases"], counts)) / sum(counts)
    report["completed_samples"] = len(report["cases"])
    if args.device == "cuda":
        report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    atomic_write(root / f"evaluation/results/fleurs/{args.language}-qwen-{args.device}.json",
                 json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps({"language": args.language, "completed": len(report["cases"]),
                      "micro_raw_cer": report["micro_raw_cer"]}), flush=True)
