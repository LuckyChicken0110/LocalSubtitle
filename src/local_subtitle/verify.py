"""Release smoke operation invoked by the actual frozen executable."""
from dataclasses import asdict
import json
from pathlib import Path
import threading
import traceback
from .domain import Clip, Settings
from .media import probe, export_clip
from .recognition.pipeline import recognize_clip
from .storage import CacheManager, atomic_write
from .timeline import render_srt


def main(request_path):
    request = json.loads(Path(request_path).read_text(encoding="utf-8"))
    target = Path(request["output"])
    target.mkdir(parents=True, exist_ok=True)
    try:
        media = probe(Path(request["source"]))
        clip = Clip("verify", 1000, min(12000, media.duration_ms), "en", media.audio_tracks[0].index)
        output_video = export_clip(media, clip, target / "clip.mp4", threading.Event())
        clipped = probe(output_video)
        cues = recognize_clip(media, clip, Settings(model_path=request["model"]), CacheManager(target / "cache"), threading.Event())
        atomic_write(target / "source.srt", render_srt(cues))
        atomic_write(target / "clip.srt", render_srt(cues, clip.start_ms, clip.end_ms))
        report = {"status": "passed", "frozen_media_probe": True, "duration_ms": media.duration_ms,
                  "export_duration_ms": clipped.duration_ms, "expected_export_duration_ms": clip.end_ms - clip.start_ms,
                  "cpu_cues": len(cues), "srt_source_and_clip_written": True, "manual_quality_review": "pending"}
        if abs(clipped.duration_ms - (clip.end_ms - clip.start_ms)) > 50 or not cues:
            raise RuntimeError("Release verification duration or transcription check failed")
        atomic_write(target / "report.json", json.dumps(report, indent=2))
    except Exception:
        atomic_write(target / "report.json", json.dumps({"status": "failed", "traceback": traceback.format_exc()}, indent=2))
        raise SystemExit(1)
