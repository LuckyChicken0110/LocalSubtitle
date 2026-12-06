"""Media subprocess boundary. All timestamps are relative to format start."""
from __future__ import annotations
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from uuid import uuid4
from .domain import AudioTrack, Clip, MediaInfo, validate_clips


class MediaError(RuntimeError):
    pass


class Cancelled(RuntimeError):
    pass


def binary(name: str) -> str:
    executable = name + (".exe" if os.name == "nt" else "")
    roots = [Path(sys.executable).parent / "media", Path(__file__).resolve().parents[2] / "resources/ffmpeg"]
    if getattr(sys, "frozen", False):
        roots.insert(0, Path(sys._MEIPASS) / "media")
    for root in roots:
        candidates = [root / executable, *root.glob(f"*/bin/{executable}")]
        for candidate in candidates:
            if candidate.is_file():
                return str(candidate)
    found = shutil.which(executable)
    if found:
        return found
    raise MediaError(f"缺少 {executable}，请恢复应用 media 目录中的媒体组件")


def run_media(args: list[str], cancel: threading.Event | None = None, timeout=None) -> bytes:
    if cancel and cancel.is_set():
        raise Cancelled("任务已取消")
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    with tempfile.TemporaryFile() as output, tempfile.TemporaryFile() as errors:
        process = subprocess.Popen(args, stdout=output, stderr=errors, creationflags=flags)
        started = time.monotonic()
        try:
            while process.poll() is None:
                if cancel and cancel.wait(0.1):
                    raise Cancelled("任务已取消")
                if not cancel:
                    time.sleep(0.1)
                if timeout is not None and time.monotonic() - started > timeout:
                    raise MediaError("媒体处理超时")
            if process.returncode:
                errors.seek(0)
                detail = errors.read().decode("utf-8", errors="replace")[-4000:]
                raise MediaError(f"子进程退出码 {process.returncode}：\n{detail}")
            output.seek(0)
            return output.read()
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def _parse_fps(streams: list[dict]) -> float:
    for s in streams:
        if s.get("codec_type") != "video":
            continue
        for key in ("avg_frame_rate", "r_frame_rate"):
            raw = str(s.get(key) or "")
            if "/" in raw:
                num, den = raw.split("/", 1)
                try:
                    n, d = float(num), float(den)
                    if d > 0 and 0 < n / d <= 240:
                        return n / d
                except ValueError:
                    pass
    return 0.0


def probe(path: Path) -> MediaInfo:
    path = Path(path).resolve(strict=True)
    try:
        raw = json.loads(run_media([binary("ffprobe"), "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)], timeout=30))
        fmt = raw.get("format", {})
        duration = round(float(fmt.get("duration", 0)) * 1000)
        start = round(float(fmt.get("start_time", 0)) * 1000)
        if duration <= 0:
            raise MediaError("无法读取媒体时长；请检查文件是否完整")
        tracks = [AudioTrack(s["index"], s.get("tags", {}).get("language", "und"), s.get("tags", {}).get("title", ""),
                             s.get("channels", 0), round(float(s.get("start_time", 0)) * 1000))
                  for s in raw["streams"] if s["codec_type"] == "audio"]
        has_video = any(s["codec_type"] == "video" for s in raw["streams"])
        return MediaInfo(path, duration, start, tracks, has_video, _parse_fps(raw["streams"]) if has_video else 0.0)
    except (ValueError, KeyError, TypeError) as exc:
        raise MediaError("无法解析媒体信息") from exc


def _check(media, clip, target, allow_silent=False):
    validate_clips([clip], media.duration_ms)
    if Path(target).resolve() == media.path.resolve():
        raise MediaError("输出不能覆盖原视频")
    if clip.audio_stream_index not in {t.index for t in media.audio_tracks}:
        if not (allow_silent and not media.audio_tracks and clip.audio_stream_index == -1):
            raise MediaError("所选音轨不存在，或视频没有音轨")


def _seek_ms(media: MediaInfo, clip: Clip) -> int:
    """Fast coarse input seek for clips far from start, keeping a 10s GOP margin."""
    max_track_delay = max((max(0, t.start_ms - media.start_ms) for t in media.audio_tracks), default=0)
    if clip.start_ms < max(15000, max_track_delay + 15000):
        return 0
    return clip.start_ms - 10000


def _audio_filter(media, clip, rate=16000, seek_ms=0):
    # Recover source-relative PTS before trimming. When starting from 0,
    # first_pts=0 preserves any initial audio track delay as leading silence.
    resample = f"aresample={rate}:async=1" + (":first_pts=0" if seek_ms == 0 else "")
    return (f"asetpts=PTS-{media.start_ms / 1000:.6f}/TB,"
            f"{resample},"
            f"atrim=start={clip.start_ms / 1000:.6f}:end={clip.end_ms / 1000:.6f},"
            f"asetpts=PTS-STARTPTS,apad=whole_dur={(clip.end_ms - clip.start_ms) / 1000:.6f}")


def _produce(args, target, cancel):
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(f".{target.stem}.{uuid4().hex}.partial{target.suffix}")
    try:
        run_media([binary("ffmpeg"), "-v", "error", "-nostdin", "-y", *args, str(partial)], cancel)
        os.replace(partial, target)
        return target
    finally:
        partial.unlink(missing_ok=True)


def extract_audio(media: MediaInfo, clip: Clip, target: Path, cancel: threading.Event, rate: int = 16000) -> Path:
    _check(media, clip, target)
    seek = _seek_ms(media, clip)
    input_args = (["-ss", f"{seek / 1000:.3f}"] if seek else []) + ["-copyts", "-i", str(media.path)]
    return _produce([*input_args, "-map", f"0:{clip.audio_stream_index}", "-vn", "-af", _audio_filter(media, clip, rate=rate, seek_ms=seek),
                     "-ac", "1", "-ar", str(rate), "-c:a", "pcm_s16le", "-t", f"{(clip.end_ms - clip.start_ms) / 1000:.6f}"], target, cancel)


def export_clip(media: MediaInfo, clip: Clip, target: Path, cancel: threading.Event) -> Path:
    _check(media, clip, target, allow_silent=True)
    if not media.has_video:
        raise MediaError("该文件没有视频画面")
    seek = _seek_ms(media, clip)
    input_args = (["-ss", f"{seek / 1000:.3f}"] if seek else []) + ["-copyts", "-i", str(media.path)]
    vf = (f"[0:v:0]setpts=PTS-{media.start_ms / 1000:.6f}/TB,"
          f"trim=start={clip.start_ms / 1000:.6f}:end={clip.end_ms / 1000:.6f},setpts=PTS-STARTPTS,pad=ceil(iw/2)*2:ceil(ih/2)*2[v]")
    audio_maps = []
    if media.audio_tracks:
        vf += f";[0:{clip.audio_stream_index}]{_audio_filter(media, clip, 48000, seek_ms=seek)}[a]"
        audio_maps = ["-map", "[a]", "-c:a", "aac", "-b:a", "192k"]
    return _produce([*input_args, "-filter_complex", vf, "-map", "[v]", *audio_maps,
                     "-c:v", "libopenh264", "-b:v", "4000k", "-pix_fmt", "yuv420p",
                     "-t", f"{(clip.end_ms - clip.start_ms) / 1000:.6f}", "-movflags", "+faststart"], target, cancel)


def export_preview(media: MediaInfo, target: Path, cancel: threading.Event) -> Path:
    """Whole-source preview with every audio track in the same ordinal order."""
    if Path(target).resolve() == media.path.resolve() or not media.has_video:
        raise MediaError("无法为该文件生成预览，且不能覆盖原视频")
    filters = [f"[0:v:0]setpts=PTS-{media.start_ms / 1000:.6f}/TB,scale=w='min(iw,1280)':h='min(ih,720)':force_original_aspect_ratio=decrease:force_divisible_by=2[v]"]
    maps = ["-map", "[v]"]
    for ordinal, track in enumerate(media.audio_tracks):
        clip = Clip("preview", 0, media.duration_ms, "en", track.index)
        filters.append(f"[0:{track.index}]{_audio_filter(media, clip, 48000)}[a{ordinal}]")
        maps.extend(["-map", f"[a{ordinal}]", f"-metadata:s:a:{ordinal}", f"language={track.language}",
                     f"-metadata:s:a:{ordinal}", f"title={track.title}"])
    return _produce(["-copyts", "-i", str(media.path), "-filter_complex", ";".join(filters), *maps,
                     "-c:v", "libopenh264", "-b:v", "1800k", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k",
                     "-t", f"{media.duration_ms / 1000:.6f}", "-movflags", "+faststart"], target, cancel)
