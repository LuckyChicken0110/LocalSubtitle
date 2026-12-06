"""Score deterministic licensed read-speech fixtures on CPU or CUDA."""
import argparse
import json
from pathlib import Path
import re
import threading
import time
from local_subtitle.domain import Clip
from local_subtitle.evaluation import score_sample
from local_subtitle.media import probe
from local_subtitle.recognition.pipeline import run_worker, map_results
from local_subtitle.storage import atomic_write

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("--language", choices=["zh", "ja", "en", "ko"], required=True)
parser.add_argument("--engine", choices=["small", "anime"], default="small")
parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
args = parser.parse_args()
if args.engine == "anime" and args.language != "ja":
    parser.error("The specialist is Japanese-only")
folder = root / "evaluation/audio/fleurs" / args.language
metadata = json.loads((folder / "samples.json").read_text(encoding="utf-8"))
target = root / "evaluation/results/fleurs"
target.mkdir(parents=True, exist_ok=True)
report = {"language": args.language, "engine": args.engine, "device": args.device, "source_revision": metadata["revision"],
          "scope": "First ten test rows, read speech with dataset transcripts; limited sample, not population accuracy or animation acceptance", "cases": []}
for row in metadata["samples"]:
    audio = folder / row["file"]
    media = probe(audio)
    baseline = root / "resources/models/whisper-small"
    request = {"audio": str(audio), "model_path": str(baseline), "language": args.language, "device": args.device}
    if args.engine == "anime":
        request.update(model_path=str(root / "resources/models/anime-whisper-int8"), alignment_model_path=str(baseline))
    started = time.monotonic()
    raw = run_worker(request, threading.Event())
    clip = Clip(str(row["id"]), 0, media.duration_ms, args.language, media.audio_tracks[0].index)
    cues = map_results(clip, raw)
    text = "".join(cue.text for cue in cues)
    reference = row["raw_transcription"]
    report["cases"].append({"id": row["id"], "file": row["file"], "reference": reference, "text": text,
        "duration_ms": media.duration_ms, "seconds": time.monotonic() - started,
        "metrics": score_sample(reference, text), "cues": len(cues),
        "cues_within_source": all(0 <= c.start_ms < c.end_ms <= media.duration_ms for c in cues)})
    characters = [len(re.sub(r"\s", "", item["reference"])) for item in report["cases"]]
    report["micro_raw_cer"] = sum(round(item["metrics"]["cer"] * count) for item, count in zip(report["cases"], characters)) / sum(characters)
    report["completed_samples"] = len(report["cases"])
    atomic_write(target / f"{args.language}-{args.engine}-{args.device}.json", json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps({"language": args.language, "engine": args.engine, "completed": report["completed_samples"],
        "micro_raw_cer": report["micro_raw_cer"]}), flush=True)
