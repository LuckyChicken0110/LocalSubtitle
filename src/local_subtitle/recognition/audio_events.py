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


VOCAL_LABELS = {
    "Laughter", "Baby laughter", "Giggle", "Snicker", "Belly laugh", "Chuckle, chortle",
    "Crying, sobbing", "Baby cry, infant cry", "Whimper", "Wail, moan", "Sigh", "Breathing",
    "Wheeze", "Snoring", "Gasp", "Pant", "Snort", "Cough", "Throat clearing", "Sneeze",
    "Screaming", "Yell", "Shout", "Bellow", "Whoop", "Whispering", "Humming", "Groan", "Grunt",
    "Children shouting", "Battle cry", "Gurgling", "Screech", "Whimper (dog)",
}


def classify_policy(scores: dict[str, float]) -> dict:
    speech = max((value for label, value in scores.items() if label in {"Speech", "Conversation", "Narration, monologue", "Speech synthesizer", "Child speech, kid speaking"}), default=0)
    vocal = max((scores.get(label, 0) for label in VOCAL_LABELS), default=0)
    singing = max(scores.get("Singing", 0), scores.get("Choir", 0), scores.get("Rapping", 0))
    music = scores.get("Music", 0)
    non_target = max(scores.get(label, 0) for label in {"Music", "Explosion", "Footsteps", "Walk, footsteps", "Gunshot, gunfire", "Engine", "Fire", "Crackle", "Sound effect"})
    if vocal >= 0.1:
        action, reason = "keep", "可能有人物发声，优先保留"
    elif speech >= 0.2 and singing >= 0.35:
        action, reason = "review", "可能对白与歌声重叠，不能自动剔除"
    elif speech >= 0.2:
        action, reason = "keep", "检测到对白"
    elif speech < 0.1 and max(singing, non_target) >= 0.65:
        action, reason = "exclude_candidate", "疑似仅背景歌声、音乐或环境音，待复核"
    else:
        action, reason = "review", "声音类型不确定，保留待回听"
    return {"action": action, "reason": reason, "speech": speech, "vocalization": vocal, "singing": singing, "music": music, "non_target": non_target}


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
    """Reversible environment-only candidates using two uncalibrated signals.

    Do not extend this weak-score rule to music/singing: quiet vocals can be
    hidden underneath music. Missing evidence always leaves the review intact.
    """
    labels = analysis.get("top_labels", [])
    environment = {"Explosion", "Footsteps", "Walk, footsteps", "Gunshot, gunfire", "Engine", "Fire", "Crackle"}
    speech, vocal = analysis.get("speech", 1), analysis.get("vocalization", 1)
    noise = analysis.get("non_target", 0)
    music_overlap = max(analysis.get("music", 0), analysis.get("singing", 0),
        max((score for label, score in labels if label in {"Music", "Singing", "Choir", "Rapping"}), default=0))
    if (analysis.get("action") == "review" and labels and labels[0][0] in environment
            and music_overlap < .05
            and speech < .05 and vocal < .02 and noise >= .05 and noise >= 3 * max(speech, vocal)
            and result.get("no_speech_prob", 0) >= .6 and result.get("avg_logprob", 0) <= -.5):
        return {**analysis, "action": "exclude_candidate", "joint_environment_candidate": True,
                "reason": "声音分类与无语音信号共同提示环境音误识别；保守过滤可恢复，请复核"}
    return analysis


def analyze_results(results: list[dict], audio: np.ndarray, folder: Path) -> list[dict]:
    classifier = EventClassifier(folder)
    duration = len(audio) / 16000
    for result in results:
        midpoint = (result["start"] + result["end"]) / 2
        left = max(0, min(midpoint - 4, duration - 8))
        right = min(duration, max(midpoint + 4, 8))
        result["audio_event"] = combine_event_evidence(classifier.classify(audio[int(left * 16000):int(right * 16000)]), result)
    extra = []
    for start in range(0, len(audio), 4 * 16000):
        end = min(start + 4 * 16000, len(audio))
        if end - start < 400:
            continue
        analysis = classifier.classify(audio[start:end])
        coverage = sum(max(0, min(end / 16000, r["end"]) - max(start / 16000, r["start"])) for r in results)
        if analysis["vocalization"] >= 0.1 and coverage < 0.15:
            extra.append({"start": start / 16000, "end": end / 16000, "text": "", "vocalization_review": True, "audio_event": analysis})
    return results + extra
