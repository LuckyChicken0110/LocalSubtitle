"""Real 30-minute synthetic media verification; no STT model required."""
import hashlib
import json
from pathlib import Path
import subprocess
import threading
import wave
import numpy as np
from local_subtitle.domain import Clip, Cue, Project, Settings
from local_subtitle.media import binary, probe, export_clip, extract_audio
from local_subtitle.storage import CacheManager, fingerprint, save_project, load_project, atomic_write
from local_subtitle.timeline import render_srt

root = Path(__file__).resolve().parents[1]
target = root / "evaluation/results/long-media/中文 长视频"
target.mkdir(parents=True, exist_ok=True)
source = target / "30分钟 源.mkv"
if not source.exists():
    subprocess.run([binary("ffmpeg"), "-v", "error", "-nostdin", "-f", "lavfi", "-i",
        "color=c=black:size=160x120:rate=25:duration=1800,drawbox=color=blue:t=fill:enable='gte(t,1795)'",
        "-f", "lavfi", "-i", r"aevalsrc=if(gte(t\,1795)\,0.1*sin(2*PI*880*t)\,0.1*sin(2*PI*440*t)):s=16000:d=1800",
        "-c:v", "mpeg4", "-c:a", "pcm_s16le", str(source)], check=True)
before = hashlib.file_digest(source.open("rb"), "sha256").hexdigest()
media = probe(source)
assert abs(media.duration_ms - 1800000) <= 40
clip = Clip("late", 1795520, 1796800, "ja", media.audio_tracks[0].index)
cancel = threading.Event()
cache = CacheManager(target / "cache")
key = cache.key(source, clip, Settings())
audio = extract_audio(media, clip, cache.path(key, ".wav"), cancel)
with wave.open(str(audio)) as stream:
    assert stream.getframerate() == 16000
    samples = np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2")
assert len(samples) == 20480
frequencies = np.fft.rfftfreq(len(samples), 1 / 16000)
dominant = float(frequencies[np.argmax(np.abs(np.fft.rfft(samples)))])
assert abs(dominant - 880) < 2, "Late source audio did not reach the late tone marker"
output = export_clip(media, clip, target / "尾部裁切.mp4", cancel)
exported = probe(output)
assert abs(exported.duration_ms - 1280) <= 50
frame = subprocess.check_output([binary("ffmpeg"), "-v", "error", "-i", str(output),
    "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
pixels = np.frombuffer(frame, dtype=np.uint8).reshape(-1, 3)
assert float(pixels[:, 2].mean()) > 200 and float(pixels[:, 0].mean()) < 20
cue = Cue("vocal", clip.id, clip.start_ms + 100, clip.start_ms + 900, "はぁー、あっ", ["合成时间轴测试"])
project = Project(source_path=str(source), source_fingerprint=fingerprint(source), duration_ms=media.duration_ms,
    clips=[clip], cues=[cue])
save_project(project, target / "长视频.lsub")
restored = load_project(target / "长视频.lsub")
assert restored.cues == [cue] and restored.clips == [clip]
original_srt = render_srt(restored.cues)
clip_srt = render_srt(restored.cues, clip.start_ms, clip.end_ms)
assert "00:29:55,620 --> 00:29:56,420" in original_srt
assert "00:00:00,100 --> 00:00:00,900" in clip_srt
assert "はぁー、あっ" in original_srt and "はぁー、あっ" in clip_srt
atomic_write(target / "原时间轴.srt", original_srt)
atomic_write(target / "尾部裁切.srt", clip_srt)
deleted = cache.clear_owned_cache()
assert not audio.exists() and output.exists() and source.exists()
assert hashlib.file_digest(source.open("rb"), "sha256").hexdigest() == before
report = {"status": "passed", "scope": "30-minute 160x120 synthetic MPEG4/PCM source; development Python APIs; not frozen EXE or full-resolution memory benchmark",
    "source_duration_ms": media.duration_ms, "clip_start_ms": clip.start_ms,
    "export_duration_ms": exported.duration_ms, "audio_samples": len(samples), "late_tone_hz": dominant,
    "late_blue_frame_verified": True, "source_unchanged": True, "project_roundtrip": True,
    "dual_srt_timebases": True, "cache_cleanup_preserves_source_and_saved_clip": True, "deleted_cache_bytes": deleted}
atomic_write(target / "report.json", json.dumps(report, indent=2))
print(json.dumps(report))
