from __future__ import annotations
import json
import math
import re
from pathlib import Path
import sys
import tempfile
import threading
import unicodedata
from uuid import uuid4
from ..domain import Clip, Cue, MediaInfo, Settings
from ..media import extract_audio, run_media
from ..storage import CacheManager


def map_results(clip: Clip, results: list[dict], event_mode="original") -> list[Cue]:
    cues = []
    for result in results:
        if not math.isfinite(float(result["start"])) or not math.isfinite(float(result["end"])):
            continue
        start = max(clip.start_ms, clip.start_ms + round(result["start"] * 1000))
        end = min(clip.end_ms, clip.start_ms + round(result["end"] * 1000))
        text = result["text"].strip()
        if end <= start or (not text and not result.get("vocalization_review")):
            continue
        reasons = []
        if text and not any(unicodedata.category(c)[0] in {"L", "N"} for c in text):
            reasons.append("仅有标点或符号，未识别出文字，建议补识别或回听补录")
        if result.get("vocalization_review"):
            reasons.append("疑似遗漏人物发声，请回听补录")
        if re.search(r"(.{1,8})\1{7,}", text):
            reasons.append("长重复输出，请确认是否为真实发声或识别循环")
        if len(text) / max((end - start) / 1000, 0.1) > 35:
            reasons.append("文字密度异常，请检查时间或识别循环")
        if result.get("avg_logprob", 0) < -0.8:
            reasons.append("识别置信度较低，建议回听")
        if result.get("no_speech_prob", 0) > 0.5:
            reasons.append("无语音概率较高，可能为发声、歌声或音效")
        if end - start < 200:
            reasons.append("极短片段，请核对边界")
        analysis = result.get("audio_event", {})
        excluded = False
        if analysis:
            action = analysis.get("action")
            if action != "keep" and analysis.get("reason"):
                reasons.append(analysis["reason"])
            if event_mode in ("conservative", "separate") and action == "exclude_candidate":
                excluded = True
                reasons.append("已按保守过滤排除导出，可勾选恢复")
        cues.append(Cue(uuid4().hex, clip.id, start, end, text, reasons, excluded, analysis))
    return cues


def run_worker(request: dict, cancel: threading.Event) -> list[dict]:
    # CUDA/native decoder failures are confined to this child process.
    with tempfile.TemporaryDirectory(prefix="local-subtitle-worker-") as temp:
        request_path = Path(temp) / "request.json"
        result_path = Path(temp) / "result.json"
        error_path = Path(temp) / "error.txt"
        request = {**request, "_result_path": str(result_path), "_error_path": str(error_path)}
        request_path.write_text(json.dumps(request), encoding="utf-8")
        if getattr(sys, "frozen", False):
            args = [sys.executable, "--worker", str(request_path)]
        else:
            args = [sys.executable, "-c", "import sys; sys.path.insert(0, sys.argv[1]); from local_subtitle.worker import main; main(sys.argv[2])",
                    str(Path(__file__).resolve().parents[2]), str(request_path)]
        try:
            run_media(args, cancel, timeout=86400)
            return json.loads(result_path.read_text(encoding="utf-8"))
        except (ValueError, OSError, RuntimeError) as exc:
            from ..media import Cancelled
            if isinstance(exc, Cancelled):
                raise
            details = error_path.read_text(encoding="utf-8") if error_path.exists() else str(exc)
            raise RuntimeError(f"识别子进程失败；若使用 CUDA，可切回 CPU 重试。\n{details}") from exc


def resolve_models(settings: Settings, language: str) -> tuple[Path, Path | None]:
    base = Path(settings.model_path)
    if language == "ja" and settings.japanese_model_path and Path(settings.japanese_model_path) != base:
        return Path(settings.japanese_model_path), base
    return base, None


def recognize_clip(media: MediaInfo, clip: Clip, settings: Settings, cache: CacheManager, cancel: threading.Event) -> list[Cue]:
    from .resources import inspect_model
    selected_model, aligner = resolve_models(settings, clip.language)
    inspect_model(selected_model)
    if aligner:
        inspect_model(aligner)
    if settings.bgm_mode != "original":
        from .resources import inspect_event_model
        if settings.event_model_path:
            inspect_event_model(Path(settings.event_model_path))
        elif settings.bgm_mode != "separate":
            inspect_event_model(Path(settings.event_model_path))
    extract_rate = 16000
    if settings.bgm_mode == "separate":
        from .resources import inspect_separator_model
        from .bgm_separator import separator_sample_rate
        inspect_separator_model(Path(settings.separator_model_path))
        extract_rate = separator_sample_rate(Path(settings.separator_model_path))
    source_record = selected_model / "source.json"
    alignment_model = str(aligner) if aligner else ""
    if source_record.exists():
        record = json.loads(source_record.read_text(encoding="utf-8"))
        allowed = record.get("languages")
        if allowed and clip.language not in allowed:
            raise ValueError("该模型只针对日语优化，请为其他语言选择多语言模型")
        if record.get("requires_alignment") and not alignment_model:
            alignment_model = record.get("alignment_model_path") or str(selected_model.parent / "whisper-small")
            inspect_model(Path(alignment_model))
    key = cache.key(media.path, clip, settings)
    audio = cache.path(key, ".wav")
    if not audio.exists():
        extract_audio(media, clip, audio, cancel, rate=extract_rate)
    results = run_worker({"audio": str(audio), "model_path": str(selected_model),
                          "device": settings.device, "language": clip.language, "alignment_model_path": alignment_model,
                          "event_model_path": settings.event_model_path if settings.bgm_mode != "original" else "",
                          "separator_model_path": settings.separator_model_path if settings.bgm_mode == "separate" else ""}, cancel)
    return map_results(clip, results, settings.bgm_mode)
