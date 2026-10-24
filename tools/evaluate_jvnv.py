"""Independent JVNV verbal+nonverbal scripts and labelled NV time intervals."""
import argparse
import hashlib
import json
from pathlib import Path
import threading
import wave
import numpy as np
from faster_whisper.audio import decode_audio
from local_subtitle.evaluation import score_sample
from local_subtitle.recognition.pipeline import run_worker
from local_subtitle.storage import atomic_write

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("--engine", choices=["small", "anime"], default="anime")
parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
parser.add_argument("--selection", type=Path, help="Explicit pre-inference selected-entry JSON")
args = parser.parse_args()
folder = root / "evaluation/audio/jvnv"
selection = args.selection or folder / "selected.json"
selected = json.loads(selection.read_text(encoding="utf-8"))
transcriptions = {parts[0]: parts[1:] for line in (folder / "jvnv_v1/transcription.csv").read_text(encoding="utf-8").splitlines()
                  if len(parts := line.split("|", 2)) == 3}
target = root / f"evaluation/results/jvnv-{args.engine}-{args.device}"
if args.selection:
    target = target.with_name(target.name + "-" + selection.stem)
target.mkdir(exist_ok=True)
report = {"engine": args.engine, "device": args.device, "license": "CC BY-SA 4.0; JVNV authors",
    "homepage": "https://sites.google.com/site/shinnosuketakamichi/research-topics/jvnv_corpus",
    "selection": selected, "selection_sha256": hashlib.sha256(selection.read_bytes()).hexdigest(),
    "reference_kind": "official recording script and NV interval labels; not independently reannotated phonetic repetitions",
    "scope": "Acted dialogue recordings; NV crop text and full dialogue scored separately; classifier-derived NV cue proposals are coarse",
    "quality_accepted": False, "cases": []}
for relative in selected:
    audio = folder / relative
    identity = audio.stem
    speaker, key = identity.split("_", 1)
    nv_text, full_text = transcriptions[key]
    labels = folder / f"jvnv_v1/nv_label/{speaker}/{identity}.txt"
    intervals = [tuple(map(float, line.split()[:2])) for line in labels.read_text().splitlines() if line.strip()]
    waveform = decode_audio(str(audio), sampling_rate=16000)
    baseline = root / "resources/models/whisper-small"
    request = {"audio": str(audio), "model_path": str(baseline), "device": args.device,
               "language": "ja", "event_model_path": str(root / "resources/models/audio-events")}
    if args.engine == "anime":
        request.update(model_path=str(root / "resources/models/anime-whisper-int8"), alignment_model_path=str(baseline))
    results = run_worker(request, threading.Event())
    full_hypothesis = "".join(r["text"] for r in results)
    proposals = [(round(r["start"] * 1000), round(r["end"] * 1000)) for r in results
                 if r.get("audio_event", {}).get("vocalization", 0) >= .1]
    crops = []
    for index, (start, end) in enumerate(intervals):
        crop = target / f"{identity}-nv-{index}.wav"
        data = waveform[round(start * 16000):round(end * 16000)]
        assert len(data) > 0
        with wave.open(str(crop), "wb") as stream:
            stream.setnchannels(1)
            stream.setsampwidth(2)
            stream.setframerate(16000)
            stream.writeframes((np.clip(data, -1, 1) * 32767).astype("<i2").tobytes())
        output = run_worker({**request, "audio": str(crop)}, threading.Event())
        text = "".join(r["text"] for r in output)
        crops.append({"start": start, "end": end, "designated_nv_text": nv_text, "text": text,
                      "diagnostic_prompt_cer": score_sample(nv_text, text)["cer"], "results": output})
    case = {"id": identity, "source": relative, "audio_sha256": hashlib.sha256(audio.read_bytes()).hexdigest(),
        "label_sha256": hashlib.sha256(labels.read_bytes()).hexdigest(), "reference": full_text,
        "text": full_hypothesis, "nv_intervals_seconds": intervals, "nv_crops": crops,
        "full_metrics": score_sample(full_text, full_hypothesis,
            reference_events=[(round(a * 1000), round(b * 1000)) for a, b in intervals], hypothesis_events=proposals),
        "nv_candidate_proposals_ms": proposals, "results": results,
        "excluded_candidates": sum(r.get("audio_event", {}).get("action") == "exclude_candidate" for r in results)}
    report["cases"].append(case)
    atomic_write(target / "report.json", json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps({"id": identity, "full_cer": case["full_metrics"]["cer"],
        "nv_proposal_recall_iou_03": case["full_metrics"]["event_recall"],
        "nv_crop_text": [c["text"] for c in crops], "excluded_candidates": case["excluded_candidates"]}, ensure_ascii=True), flush=True)
