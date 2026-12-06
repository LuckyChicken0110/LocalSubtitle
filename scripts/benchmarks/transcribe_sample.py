"""Local smoke run on a user-provided sample; no external upload."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import threading
import time
from local_subtitle.domain import Clip, Project, Settings
from local_subtitle.media import probe
from local_subtitle.recognition.pipeline import recognize_clip
from local_subtitle.storage import CacheManager, atomic_write, fingerprint, save_project
from local_subtitle.timeline import render_srt

parser = argparse.ArgumentParser()
parser.add_argument("video", type=Path)
parser.add_argument("--model", type=Path, required=True)
parser.add_argument("--language", choices=["en", "ja", "zh", "ko"], default="en")
parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--event-model", type=Path)
parser.add_argument("--bgm-mode", choices=["original", "review", "conservative"], default="original")
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)
media = probe(args.video)
clip = Clip("sample", 0, media.duration_ms, args.language, media.audio_tracks[0].index)
settings = Settings(model_path=str(args.model.resolve()), device=args.device, bgm_mode=args.bgm_mode,
                    event_model_path=str(args.event_model.resolve()) if args.event_model else "")
started = time.monotonic()
cues = recognize_clip(media, clip, settings, CacheManager(args.output / "cache"), threading.Event())
project = Project(source_path=str(media.path), source_fingerprint=fingerprint(media.path), duration_ms=media.duration_ms,
                  clips=[clip], cues=cues, settings=settings)
save_project(project, args.output / "test.lsub")
atomic_write(args.output / "test.srt", render_srt(cues))
summary = {"source": str(media.path), "duration_ms": media.duration_ms, "elapsed_seconds": time.monotonic() - started,
           "device": args.device, "language": args.language, "cues": len(cues), "excluded_cues": sum(c.excluded for c in cues),
           "review_cues": sum(bool(c.review_reasons) for c in cues),
           "quality_status": "unreviewed; successful execution does not establish transcript accuracy"}
atomic_write(args.output / "smoke-result.json", json.dumps(summary, indent=2))
print(json.dumps(summary), flush=True)
