"""1080p 30-minute long-media stress test: seek speed, accuracy, cancellation, memory, cache."""
import hashlib
import json
from pathlib import Path
import subprocess
import threading
import time
import tracemalloc
import wave
import numpy as np
from local_subtitle.domain import Clip, Cue, Project, Settings
from local_subtitle.media import Cancelled, binary, probe, export_clip, extract_audio
from local_subtitle.storage import CacheManager, fingerprint, save_project, load_project, atomic_write
from local_subtitle.timeline import render_srt


def _rss_mb() -> float:
    import ctypes
    from ctypes import wintypes

    class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    counters = PROCESS_MEMORY_COUNTERS()
    counters.cb = ctypes.sizeof(counters)
    kernel32 = ctypes.windll.kernel32
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
    kernel32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
    handle = kernel32.GetCurrentProcess()
    if kernel32.K32GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
        return round(counters.PeakWorkingSetSize / 1048576, 2)
    return 0.0


def main():
    root = Path(__file__).resolve().parents[1]
    target = root / "evaluation/results/hd-long-media/中文 1080p"
    target.mkdir(parents=True, exist_ok=True)
    source = target / "30分钟 1080p.mkv"

    t0 = time.monotonic()
    if not source.exists():
        # Build a real 1920x1080 30-minute video fast by looping a 10s segment (179x) + 10s tail marker (blue + 880Hz).
        body = target / "_body10s.mkv"
        tail = target / "_tail10s.mkv"
        concat_list = target / "_concat.txt"
        subprocess.run([
            binary("ffmpeg"), "-v", "error", "-nostdin", "-y",
            "-f", "lavfi", "-i", "color=c=black:size=1920x1080:rate=25:duration=10",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=10",
            "-c:v", "libopenh264", "-b:v", "2000k", "-g", "25", "-pix_fmt", "yuv420p",
            "-c:a", "pcm_s16le", str(body),
        ], check=True)
        subprocess.run([
            binary("ffmpeg"), "-v", "error", "-nostdin", "-y",
            "-f", "lavfi", "-i", "color=c=black:size=1920x1080:rate=25:duration=10,drawbox=color=blue:t=fill:enable='gte(t,5)'",
            "-f", "lavfi", "-i", r"aevalsrc=if(gte(t\,5)\,0.15*sin(2*PI*880*t)\,0.15*sin(2*PI*440*t)):s=48000:d=10",
            "-c:v", "libopenh264", "-b:v", "2000k", "-g", "25", "-pix_fmt", "yuv420p",
            "-c:a", "pcm_s16le", str(tail),
        ], check=True)
        lines = [f"file '{body.name}'\n"] * 179 + [f"file '{tail.name}'\n"]
        concat_list.write_text("".join(lines), encoding="utf-8")
        subprocess.run([
            binary("ffmpeg"), "-v", "error", "-nostdin", "-y",
            "-f", "concat", "-safe", "0", "-i", str(concat_list),
            "-c", "copy", str(source),
        ], check=True)
        body.unlink(missing_ok=True)
        tail.unlink(missing_ok=True)
        concat_list.unlink(missing_ok=True)
    generate_s = round(time.monotonic() - t0, 3)

    tracemalloc.start()
    before_sha = hashlib.file_digest(source.open("rb"), "sha256").hexdigest()
    source_mb = round(source.stat().st_size / 1048576, 2)

    t_probe = time.monotonic()
    media = probe(source)
    probe_s = round(time.monotonic() - t_probe, 3)
    assert abs(media.duration_ms - 1800000) <= 500, f"unexpected duration {media.duration_ms}"

    clip = Clip("late-hd", 1795520, 1796800, "ja", media.audio_tracks[0].index)
    cancel = threading.Event()
    cache = CacheManager(target / "cache")
    key = cache.key(source, clip, Settings())

    t_audio = time.monotonic()
    audio = extract_audio(media, clip, cache.path(key, ".wav"), cancel)
    extract_s = round(time.monotonic() - t_audio, 3)
    with wave.open(str(audio)) as stream:
        assert stream.getframerate() == 16000
        samples = np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2")
    assert len(samples) == 20480
    freqs = np.fft.rfftfreq(len(samples), 1 / 16000)
    dominant = float(freqs[np.argmax(np.abs(np.fft.rfft(samples)))])
    assert abs(dominant - 880) < 3, f"expected 880Hz, got {dominant}"

    t_export = time.monotonic()
    output = export_clip(media, clip, target / "尾部1080p裁切.mp4", cancel)
    export_s = round(time.monotonic() - t_export, 3)
    exported = probe(output)
    assert abs(exported.duration_ms - 1280) <= 60
    frame = subprocess.check_output([
        binary("ffmpeg"), "-v", "error", "-i", str(output),
        "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
    ])
    pixels = np.frombuffer(frame, dtype=np.uint8).reshape(-1, 3)
    assert len(pixels) == 1920 * 1080
    assert float(pixels[:, 2].mean()) > 200 and float(pixels[:, 0].mean()) < 20

    # Real mid-flight cancellation test on a 60s 1080p clip export
    cancel_event = threading.Event()
    cancel_target = target / "cancelled_clip.mp4"
    long_clip = Clip("cancel-test", 900000, 960000, "ja", media.audio_tracks[0].index)
    cancel_result = {"cancelled": False, "elapsed_s": 0.0}

    def trigger_cancel():
        time.sleep(0.6)
        cancel_event.set()

    timer = threading.Thread(target=trigger_cancel, daemon=True)
    t_cancel = time.monotonic()
    timer.start()
    try:
        export_clip(media, long_clip, cancel_target, cancel_event)
    except Cancelled:
        cancel_result["cancelled"] = True
    cancel_result["elapsed_s"] = round(time.monotonic() - t_cancel, 3)
    timer.join(timeout=2)
    assert cancel_result["cancelled"], "60s 1080p export should cancel cleanly"
    assert not cancel_target.exists()
    assert not list(target.glob("*.partial*"))

    cue = Cue("vocal", clip.id, clip.start_ms + 100, clip.start_ms + 900, "はぁー、あっ")
    project = Project(source_path=str(source), source_fingerprint=fingerprint(source),
                      duration_ms=media.duration_ms, clips=[clip], cues=[cue])
    save_project(project, target / "1080p.lsub")
    restored = load_project(target / "1080p.lsub")
    assert restored.cues == [cue] and restored.clips == [clip]
    original_srt = render_srt(restored.cues)
    clip_srt = render_srt(restored.cues, clip.start_ms, clip.end_ms)
    assert "00:29:55,620 --> 00:29:56,420" in original_srt
    assert "00:00:00,100 --> 00:00:00,900" in clip_srt

    deleted = cache.clear_owned_cache()
    assert not audio.exists() and output.exists() and source.exists()
    assert hashlib.file_digest(source.open("rb"), "sha256").hexdigest() == before_sha

    _, peak_py_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    report = {
        "status": "passed",
        "scope": "30-minute 1920x1080 H.264/AAC synthetic MKV; real FFmpeg seek, export, mid-flight cancel, cache & memory",
        "resolution": "1920x1080",
        "source_mb": source_mb,
        "source_duration_ms": media.duration_ms,
        "generate_seconds": generate_s,
        "probe_seconds": probe_s,
        "tail_extract_audio_seconds": extract_s,
        "tail_export_1080p_seconds": export_s,
        "cancel_mid_export": cancel_result,
        "late_tone_hz": round(dominant, 2),
        "late_blue_1080p_frame_verified": True,
        "peak_process_rss_mb": _rss_mb(),
        "peak_python_heap_mb": round(peak_py_bytes / 1048576, 2),
        "deleted_cache_bytes": deleted,
        "source_unchanged": True,
    }
    atomic_write(target / "report.json", json.dumps(report, indent=2))
    atomic_write(root / "evaluation/hd-long-media-2026-12-06.json", json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
