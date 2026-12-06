"""Versioned projects and a flat, application-owned cache."""
from __future__ import annotations
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from .domain import Clip, Cue, Project, Settings, validate_clips


def atomic_write(target: Path, text: str) -> None:
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, target)
    finally:
        Path(name).unlink(missing_ok=True)


def validate_project(project: Project):
    if project.version != 1 or type(project.duration_ms) is not int or project.duration_ms < 0:
        raise ValueError("不支持的项目版本或时长")
    validate_clips(project.clips, project.duration_ms)
    clips = {c.id: c for c in project.clips}
    ids = set()
    for cue in project.cues:
        clip = clips.get(cue.clip_id)
        if (not clip or type(cue.start_ms) is not int or type(cue.end_ms) is not int
                or not clip.start_ms <= cue.start_ms < cue.end_ms <= clip.end_ms
                or cue.id in ids or not isinstance(cue.text, str) or not isinstance(cue.translation, str)
                or type(cue.excluded) is not bool or not isinstance(cue.audio_event, dict)
                or not isinstance(cue.review_reasons, list) or any(not isinstance(r, str) for r in cue.review_reasons)
                or not isinstance(cue.text_history, list)
                or any(not isinstance(h, dict) or not isinstance(h.get("before"), str) or not isinstance(h.get("after"), str)
                       for h in cue.text_history)):
            raise ValueError("字幕引用、时间或内容无效")
        ids.add(cue.id)
    if project.settings.device not in ("cpu", "cuda") or project.settings.engine != "whisper":
        raise ValueError("不支持的识别配置")
    if project.settings.bgm_mode not in ("original", "review", "conservative", "separate"):
        raise ValueError("不支持的 BGM 处理模式")


def save_project(project: Project, target: Path) -> None:
    validate_project(project)
    if project.source_path and Path(target).resolve() == Path(project.source_path).resolve():
        raise ValueError("项目不能覆盖原视频")
    atomic_write(target, json.dumps(asdict(project), ensure_ascii=False, indent=2))


def load_project(path: Path) -> Project:
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if raw.get("version") != 1:
            raise ValueError("不支持的项目版本")
        raw["clips"] = [Clip(**c) for c in raw.get("clips", [])]
        cues = []
        for item in raw.get("cues", []):
            cue = Cue(**item)
            # Smoothly migrate legacy retry history stored inside audio_event.
            legacy = cue.audio_event.pop("_text_retry_history", None) if isinstance(cue.audio_event, dict) else None
            if not cue.text_history and isinstance(legacy, list):
                cue.text_history = [e for e in legacy if isinstance(e, dict)
                                    and isinstance(e.get("before"), str) and isinstance(e.get("after"), str)]
            cues.append(cue)
        raw["cues"] = cues
        raw["settings"] = Settings(**raw.get("settings", {}))
        result = Project(**raw)
        validate_project(result)
        return result
    except (TypeError, KeyError, json.JSONDecodeError) as exc:
        raise ValueError("项目文件格式无效") from exc


def fingerprint(source: Path) -> str:
    source = Path(source)
    size = source.stat().st_size
    digest = hashlib.sha256(str(size).encode())
    with source.open("rb") as stream:
        digest.update(stream.read(1024 * 1024))
        if size > 1024 * 1024:
            stream.seek(max(0, size - 1024 * 1024))
            digest.update(stream.read())
    return digest.hexdigest()


class CacheManager:
    def __init__(self, root: Path):
        self.root = Path(root)
        if self.root.is_symlink() or self.root.is_junction():
            raise ValueError("缓存目录不能为链接")
        self.root.mkdir(parents=True, exist_ok=True)

    def key(self, source: Path, clip: Clip, settings: Settings) -> str:
        payload = {"source": fingerprint(source), "mtime": source.stat().st_mtime_ns,
                   "clip": asdict(clip), "settings": asdict(settings), "pipeline": 1}
        if settings.model_path and Path(settings.model_path).is_dir():
            payload["model_files"] = [(f.name, f.stat().st_size, f.stat().st_mtime_ns)
                                      for f in sorted(Path(settings.model_path).iterdir()) if f.is_file()]
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    def path(self, key: str, suffix: str) -> Path:
        if not re.fullmatch(r"[a-f0-9]{64}", key) or suffix not in (".wav", ".mp4", ".json"):
            raise ValueError("无效的缓存文件名")
        return self.root / (key + suffix)

    def _owned(self):
        return [f for f in self.root.iterdir() if re.fullmatch(r"[a-f0-9]{64}\.(wav|mp4|json)", f.name)
                and not f.is_symlink() and not f.is_junction() and f.is_file()]

    def size(self) -> int:
        return sum(f.stat().st_size for f in self._owned())

    def clear_owned_cache(self) -> int:
        files = self._owned()
        count = sum(f.stat().st_size for f in files)
        for f in files:
            f.unlink(missing_ok=True)
        return count
