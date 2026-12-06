from __future__ import annotations
import re
from .domain import Cue


def format_time(milliseconds: int, *, srt=False) -> str:
    if milliseconds < 0:
        raise ValueError("时间不能为负数")
    seconds, ms = divmod(milliseconds, 1000)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02}{',' if srt else '.'}{ms:03}"


def parse_time(text: str) -> int:
    match = re.fullmatch(r"(\d+):([0-5]\d):([0-5]\d)(?:[.,](\d{1,3}))?", text.strip())
    if not match:
        raise ValueError("时间格式：HH:MM:SS.mmm")
    hours, minutes, seconds = map(int, match.group(1, 2, 3))
    return ((hours * 60 + minutes) * 60 + seconds) * 1000 + int((match[4] or "0").ljust(3, "0"))


def render_srt(cues: list[Cue], start_ms=0, end_ms=None, *, mode: str = "original") -> str:
    if start_ms < 0 or (end_ms is not None and end_ms <= start_ms):
        raise ValueError("无效的导出范围")
    if mode not in ("original", "translation", "bilingual"):
        raise ValueError("不支持的字幕导出模式")
    blocks = []
    for cue in sorted(cues, key=lambda c: (c.start_ms, c.end_ms)):
        if cue.excluded:
            continue
        start = max(cue.start_ms, start_ms)
        end = min(cue.end_ms, end_ms) if end_ms is not None else cue.end_ms
        orig = cue.text.replace("\r\n", "\n").replace("\r", "\n").strip()
        trans = cue.translation.replace("\r\n", "\n").replace("\r", "\n").strip()
        if mode == "original":
            text = orig
        elif mode == "translation":
            text = trans or orig
        else:
            text = f"{trans}\n{orig}" if (trans and orig and trans != orig) else (trans or orig)
        if end <= start or not text:
            continue
        # Empty lines are block separators in SRT, not in-cue paragraphs.
        text = re.sub(r"\n\s*\n", "\n", text)
        blocks.append(f"{len(blocks) + 1}\n{format_time(start - start_ms, srt=True)} --> {format_time(end - start_ms, srt=True)}\n{text}")
    return "\n\n".join(blocks) + ("\n" if blocks else "")
