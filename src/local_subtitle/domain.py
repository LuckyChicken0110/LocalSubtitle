from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path

LANGUAGES = {"zh": "中文", "ja": "日本語", "en": "English", "ko": "한국어"}


@dataclass
class Clip:
    id: str
    start_ms: int
    end_ms: int
    language: str
    audio_stream_index: int


@dataclass
class Cue:
    id: str
    clip_id: str
    start_ms: int
    end_ms: int
    text: str
    review_reasons: list[str] = field(default_factory=list)
    excluded: bool = False
    audio_event: dict = field(default_factory=dict)
    text_history: list[dict] = field(default_factory=list)
    translation: str = ""


@dataclass
class AudioTrack:
    index: int
    language: str = "und"
    title: str = ""
    channels: int = 0
    start_ms: int = 0


@dataclass
class MediaInfo:
    path: Path
    duration_ms: int
    start_ms: int = 0
    audio_tracks: list[AudioTrack] = field(default_factory=list)
    has_video: bool = True
    fps: float = 0.0


@dataclass
class Settings:
    engine: str = "whisper"
    model_path: str = ""
    device: str = "cpu"
    bgm_mode: str = "original"
    event_model_path: str = ""
    japanese_model_path: str = ""
    separator_model_path: str = ""
    translator_ja_path: str = ""
    translator_general_path: str = ""
    translator_api_url: str = ""
    translator_api_key: str = ""
    translator_api_model: str = ""


@dataclass
class Project:
    version: int = 1
    source_path: str = ""
    source_fingerprint: str = ""
    duration_ms: int = 0
    clips: list[Clip] = field(default_factory=list)
    cues: list[Cue] = field(default_factory=list)
    settings: Settings = field(default_factory=Settings)


def validate_clips(clips: list[Clip], duration_ms: int) -> None:
    previous_end = 0
    ids = set()
    for clip in sorted(clips, key=lambda c: c.start_ms):
        if (type(clip.start_ms) is not int or type(clip.end_ms) is not int
                or not 0 <= clip.start_ms < clip.end_ms <= duration_ms):
            raise ValueError("片段起止时间必须位于视频内，且结束晚于开始")
        if clip.start_ms < previous_end:
            raise ValueError("用于识别的片段不能重叠")
        if clip.id in ids or not clip.id:
            raise ValueError("片段 ID 重复或为空")
        if clip.language not in LANGUAGES or type(clip.audio_stream_index) is not int or clip.audio_stream_index < -1:
            raise ValueError("无效的片段语言或音轨")
        ids.add(clip.id)
        previous_end = clip.end_ms
