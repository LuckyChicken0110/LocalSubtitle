"""Optional AudioSet event analysis. Scores are not calibrated correctness.

AST feature math follows the inspected Transformers v4.57.1 NumPy path
(Apache-2.0, Hugging Face / librosa / torchaudio authors). Numerical fixture
is generated independently from that upstream source. No Torch dependency.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np


def ast_features(audio: np.ndarray) -> np.ndarray:
    waveform = np.asarray(audio, dtype=np.float64).reshape(-1)
    if len(waveform) < 400:
        waveform = np.pad(waveform, (0, 400 - len(waveform)))
    waveform = waveform[:164080]
    frames = np.lib.stride_tricks.sliding_window_view(waveform, 400)[::160][:1024].copy()
    frames -= frames.mean(axis=1, keepdims=True)
    frames[:, 1:] -= 0.97 * frames[:, :-1]
    frames[:, 0] *= 0.03
    frames *= np.hanning(400)
    # Upstream stores FFT values as complex64 before computing power.
    spectrum = np.fft.rfft(frames, n=512).astype(np.complex64)
    power = np.abs(spectrum, dtype=np.float64) ** 2
    mel = lambda hz: 1127 * np.log1p(hz / 700)
    centers = np.linspace(mel(20), mel(8000), 130)
    frequencies = mel(np.arange(257) * (16000 / 512))
    differences = np.diff(centers)
    slopes = centers[None, :] - frequencies[:, None]
    filters = np.maximum(0, np.minimum(-slopes[:, :-2] / differences[:-1], slopes[:, 2:] / differences[1:]))
    fbank = np.log(np.maximum(1.192092955078125e-7, power @ filters)).astype(np.float32)
    padded = np.zeros((1024, 128), dtype=np.float32)
    padded[:len(fbank)] = fbank
    return ((padded + 4.2677393) / (4.5689974 * 2))[None].astype(np.float32)


SPEECH_LABELS = {
    "Speech", "Conversation", "Narration, monologue", "Speech synthesizer", "Child speech, kid speaking",
}

VOCAL_LABELS = {
    "Laughter", "Baby laughter", "Giggle", "Snicker", "Belly laugh", "Chuckle, chortle",
    "Crying, sobbing", "Baby cry, infant cry", "Whimper", "Wail, moan", "Sigh", "Breathing",
    "Wheeze", "Snoring", "Gasp", "Pant", "Snort", "Cough", "Throat clearing", "Sneeze",
    "Screaming", "Yell", "Shout", "Bellow", "Whoop", "Whispering", "Humming", "Groan", "Grunt",
    "Children shouting", "Battle cry", "Gurgling", "Screech", "Whimper (dog)",
}

SINGING_LABELS = {
    "Singing", "Choir", "Rapping", "Male singing", "Female singing",
    "Child singing", "Synthetic singing", "Vocal music", "Opera", "Chant", "Yodeling",
}

ENVIRONMENT_LABELS = {
    "Explosion", "Footsteps", "Walk, footsteps", "Gunshot, gunfire", "Engine", "Fire", "Crackle", "Sound effect",
}


def classify_policy(scores: dict[str, float]) -> dict:
    speech = max((scores.get(label, 0.0) for label in SPEECH_LABELS), default=0.0)
    vocal = max((scores.get(label, 0.0) for label in VOCAL_LABELS), default=0.0)
    singing = max((scores.get(label, 0.0) for label in SINGING_LABELS), default=0.0)
    music = scores.get("Music", 0.0)
    non_target = max(music, max((scores.get(label, 0.0) for label in ENVIRONMENT_LABELS), default=0.0))
    vocalization_dominant = bool(vocal >= 0.1 and vocal > speech and speech < 0.25)
    if vocal >= 0.1:
        action, reason = "keep", "检测到人物发声" if vocalization_dominant else ""
    elif speech >= 0.2 and singing >= 0.35:
        action, reason = "review", "对白与歌声重叠，建议回听"
    elif speech >= 0.2:
        action, reason = "keep", ""
    elif speech < 0.1 and max(singing, non_target) >= 0.65:
        action, reason = "exclude_candidate", "疑似背景歌声、音乐或环境音"
    else:
        action, reason = "review", "声音类型不明确，建议回听"
    return {
        "action": action,
        "reason": reason,
        "speech": speech,
        "vocalization": vocal,
        "vocalization_dominant": vocalization_dominant,
        "singing": singing,
        "music": music,
        "non_target": non_target,
    }


class EventClassifier:
    def __init__(self, folder: Path):
        import onnxruntime as ort
        folder = Path(folder)
        configuration = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        self.labels = configuration["id2label"]
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        self.session = ort.InferenceSession(str(folder / "model_quantized.onnx"), sess_options=options, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def classify(self, audio: np.ndarray) -> dict:
        logits = self.session.run(None, {self.input_name: ast_features(audio)})[0].reshape(-1)
        probabilities = 1 / (1 + np.exp(-np.clip(logits, -60, 60)))
        scores = {self.labels[str(index)]: float(value) for index, value in enumerate(probabilities)}
        return {**classify_policy(scores), "top_labels": sorted(scores.items(), key=lambda item: item[1], reverse=True)[:10]}


def combine_event_evidence(analysis: dict, result: dict) -> dict:
    """Flag low-confidence pure environment hallucinations without touching music/voice overlaps."""
    labels = analysis.get("top_labels", [])
    environment = ENVIRONMENT_LABELS - {"Sound effect"}
    speech, vocal = analysis.get("speech", 1.0), analysis.get("vocalization", 1.0)
    noise = analysis.get("non_target", 0.0)
    music_overlap = max(
        analysis.get("music", 0.0),
        analysis.get("singing", 0.0),
        max((score for label, score in labels if label in SINGING_LABELS | {"Music"}), default=0.0),
    )
    if (analysis.get("action") == "review" and labels and labels[0][0] in environment
            and music_overlap < 0.05
            and speech < 0.07 and vocal < 0.02 and noise >= 0.05 and noise >= 2.5 * max(speech, vocal)
            and result.get("no_speech_prob", 0.0) >= 0.6 and result.get("avg_logprob", 0.0) <= -0.5):
        return {**analysis, "action": "exclude_candidate", "joint_environment_candidate": True,
                "reason": "疑似环境音误识别（保守过滤可恢复）"}
    return analysis


def apply_separator_evidence(analysis: dict, stem_metrics: dict[str, float]) -> dict:
    """Combine MRX 3-stem energy drop with AST vocalization protection.

    Pure singing/music and pure SFX drop >25 dB in MRX's dialogue stem while
    real dialogue and voiced vocalizations stay within ~0-8 dB of the mix.
    Unvoiced breath/sighs are protected by AST's vocalization score (>= 0.1).
    """
    updated = {**analysis, "separator_stems": stem_metrics}
    drop_db = float(stem_metrics.get("dialogue_drop_db", 0.0))
    vocal = float(analysis.get("vocalization", 0.0))
    if drop_db >= 25.0 and vocal < 0.1 and analysis.get("action") != "exclude_candidate":
        return {**updated, "action": "exclude_candidate", "separator_non_dialogue": True,
                "reason": "去 BGM 分离检测到纯背景音乐、歌声或环境音（可勾选恢复）"}
    return updated


def cue_audio_window(results: list[dict], index: int, duration: float) -> tuple[float, float]:
    """Return a local audio slice for one cue without cross-cue leakage on normal spans."""
    start, end = float(results[index]["start"]), float(results[index]["end"])
    prev_end = max((float(r["end"]) for j, r in enumerate(results) if j != index and float(r["end"]) <= start + 1e-6), default=0.0)
    next_start = min((float(r["start"]) for j, r in enumerate(results) if j != index and float(r["start"]) >= end - 1e-6), default=duration)
    left = max(prev_end, start - 0.15)
    right = min(next_start, end + 0.15)
    min_window = min(duration, 2.0)
    if right - left < min_window:
        need = (min_window - (right - left)) / 2
        left = max(prev_end, left - need)
        right = min(next_start, right + need)
    # Very short (< 1.0s) back-to-back cues still need minimal acoustic texture for AST.
    floor_window = min(duration, 2.5)
    if right - left < min(duration, 1.0):
        mid = (start + end) / 2
        left = max(0.0, min(mid - floor_window / 2, duration - floor_window))
        right = min(duration, left + floor_window)
    return max(0.0, left), min(duration, right)


def _trim_active_span(segment: np.ndarray, offset_s: float, sr: int = 16000) -> tuple[float, float]:
    """Tighten a candidate gap to its energetic vocalization region using 50ms RMS frames."""
    frame = sr // 20
    if len(segment) < frame * 2:
        return offset_s, offset_s + len(segment) / sr
    trimmed_len = (len(segment) // frame) * frame
    rms = np.sqrt(np.mean(segment[:trimmed_len].reshape(-1, frame) ** 2, axis=1))
    peak = float(rms.max())
    if peak <= 1e-4:
        return offset_s, offset_s + len(segment) / sr
    active = np.flatnonzero(rms >= peak * 0.15)
    if len(active) == 0:
        return offset_s, offset_s + len(segment) / sr
    s = max(0.0, active[0] * 0.05 - 0.1)
    e = min(len(segment) / sr, (active[-1] + 1) * 0.05 + 0.1)
    return offset_s + s, offset_s + e


def analyze_results(results: list[dict], audio: np.ndarray, folder: Path) -> list[dict]:
    classifier = EventClassifier(folder)
    duration = len(audio) / 16000
    for index, result in enumerate(results):
        left, right = cue_audio_window(results, index, duration)
        segment = audio[int(left * 16000):int(right * 16000)]
        result["audio_event"] = combine_event_evidence(classifier.classify(segment), result)
    # Scan only substantial uncovered gaps (>= 1.5s) with real acoustic energy for missed vocalizations.
    covered = sorted((max(0.0, float(r["start"])), min(duration, float(r["end"]))) for r in results if r["end"] > r["start"])
    gaps = []
    cursor = 0.0
    for s, e in covered:
        if s - cursor >= 1.5:
            gaps.append((cursor, s))
        cursor = max(cursor, e)
    if duration - cursor >= 1.5:
        gaps.append((cursor, duration))
    extra = []
    for gap_start, gap_end in gaps:
        pos = gap_start
        while pos < gap_end:
            win_end = min(gap_end, pos + 2.5)
            if win_end - pos < 0.8:
                break
            chunk = audio[int(pos * 16000):int(win_end * 16000)]
            if len(chunk) >= 400 and float(np.sqrt(np.mean(chunk ** 2))) >= 0.015:
                analysis = classifier.classify(chunk)
                if analysis.get("vocalization_dominant") and analysis.get("vocalization", 0.0) >= 0.35:
                    ts, te = _trim_active_span(chunk, pos)
                    if te - ts >= 0.2:
                        extra.append({"start": ts, "end": te, "text": "", "vocalization_review": True, "audio_event": analysis})
            pos = win_end
    return results + extra
