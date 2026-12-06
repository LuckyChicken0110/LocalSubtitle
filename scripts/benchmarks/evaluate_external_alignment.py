"""Experimental external-text alignment; shift consistency is NOT timing truth."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from faster_whisper import WhisperModel
from faster_whisper.audio import decode_audio
from faster_whisper.tokenizer import Tokenizer
from local_subtitle.recognition.cuda_runtime import configure_cuda
from local_subtitle.recognition.forced_alignment import repair_word_spans
from local_subtitle.recognition.segmenting import split_words
from local_subtitle.storage import atomic_write

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("--language", choices=["zh", "ja", "en", "ko"], default="zh")
parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
args = parser.parse_args()
if args.device == "cuda":
    configure_cuda(root / "resources/cuda")
aligner = WhisperModel(str(root / "resources/models/whisper-small"), device=args.device,
    compute_type="float16" if args.device == "cuda" else "int8", local_files_only=True, cpu_threads=4)
tokenizer = Tokenizer(aligner.hf_tokenizer, aligner.model.is_multilingual, task="transcribe", language=args.language)
source = root / f"evaluation/results/fleurs/{args.language}-qwen-cuda.json"
transcriptions = json.loads(source.read_text(encoding="utf-8"))
report = {"device": args.device, "text_source": str(source.relative_to(root)), "language": args.language,
    "scope": "short external-text alignment feasibility; inserted silence shift consistency only; no independent timing reference",
    "timing_quality_accepted": False, "cases": []}
for case in transcriptions["cases"]:
    audio = decode_audio(str(root / f"evaluation/audio/fleurs/{args.language}" / case["file"]), sampling_rate=16000)
    # Whisper single-window alignment has a 30-second limit; do not truncate.
    if len(audio) > 28 * 16000:
        raise ValueError("Fixture exceeds shift experiment window")
    versions = []
    for shift in (0, 2):
        waveform = np.pad(audio, (shift * 16000, 0))
        started = time.monotonic()
        raw = aligner.find_alignment(tokenizer, [tokenizer.encode(case["text"])],
            aligner.encode(aligner.feature_extractor(waveform)), len(waveform) // 160)[0]
        words = repair_word_spans(raw, len(waveform) / 16000)
        versions.append({"shift_seconds": shift, "seconds": time.monotonic() - started,
            "raw_zero_spans": sum(int(w["end"] <= w["start"]) for w in raw), "words": words,
            "text_preserved": "".join(w["word"] for w in words).strip() == case["text"].strip(),
            "cues": split_words(words, args.language)})
    a, b = versions
    same_words = [w["word"] for w in a["words"]] == [w["word"] for w in b["words"]]
    errors = [abs(y[key] - x[key] - 2) for x, y in zip(a["words"], b["words"])
              for key in ("start", "end")] if same_words else []
    report["cases"].append({"id": case["id"], "file": case["file"], "versions": versions,
        "shift_word_sequence_equal": same_words, "max_shift_error_ms": max(errors) * 1000 if errors else None})
    atomic_write(root / f"evaluation/results/fleurs/{args.language}-external-alignment-{args.device}.json",
                 json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps({"completed": len(report["cases"]), "text_preserved": all(v["text_preserved"] for v in versions),
                      "max_shift_error_ms": report["cases"][-1]["max_shift_error_ms"]}), flush=True)
