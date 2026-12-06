"""Text-only Japanese decoder plus a separate, compatible Whisper aligner.

The two-layer anime model inherits invalid 32-layer attention-head indices.
Never invoke its native word alignment or invent replacement head indices.
"""
import numpy as np
from faster_whisper.tokenizer import Tokenizer
from .segmenting import has_content, is_punct_only, split_words


def repair_word_spans(words: list[dict], duration: float) -> list[dict]:
    repaired = []
    pending_text = ""
    pending_start = None
    for word in words:
        start = min(duration, max(0.0, float(word["start"])))
        end = min(duration, max(0.0, float(word["end"])))
        if end <= start:
            pending_text += word["word"]
            pending_start = start if pending_start is None else min(start, pending_start)
            continue
        repaired.append({"word": pending_text + word["word"], "start": min(start, pending_start) if pending_start is not None else start, "end": end})
        pending_text, pending_start = "", None
    if pending_text:
        if repaired:
            repaired[-1]["word"] += pending_text
        elif duration > 0:
            repaired.append({"word": pending_text, "start": 0, "end": duration})
    return repaired


def plan_chunks(audio: np.ndarray, target_s: float = 12.0, search_s: float = 2.5, sr: int = 16000) -> list[tuple[int, int]]:
    """Split audio near target_s at real acoustic pauses so words/vocalizations aren't sliced mid-syllable."""
    n = len(audio)
    target = int(round(target_s * sr))
    margin = int(round(search_s * sr))
    frame = sr // 10  # 100ms RMS frames
    chunks = []
    start = 0
    while start < n:
        if n - start <= target:
            chunks.append((start, n))
            break
        nominal = start + target
        lo = max(start + sr * 6, nominal - margin)
        hi = min(n - sr // 2, nominal + margin)
        cut = nominal
        if hi - lo >= frame * 4:
            region = audio[lo:hi]
            count = len(region) // frame
            rms = np.sqrt(np.mean(region[:count * frame].reshape(count, frame).astype(np.float64) ** 2, axis=1))
            mean_rms = float(np.mean(rms))
            min_idx = int(np.argmin(rms))
            # Only shift off nominal when there is an actual acoustic dip (< 50% of local mean).
            if mean_rms > 1e-6 and float(rms[min_idx]) < mean_rms * 0.5:
                cut = lo + min_idx * frame + frame // 2
        chunks.append((start, cut))
        start = cut
    return chunks


def transcribe_with_aligner(engine, aligner, audio, language):
    tokenizer = Tokenizer(aligner.hf_tokenizer, aligner.model.is_multilingual, task="transcribe", language=language)
    results = []
    # Each chunk owns its interval; pause-aware boundaries prevent splitting words mid-syllable.
    context = 16000
    for start, end in plan_chunks(audio):
        left = max(0, start - context)
        right = min(len(audio), end + context)
        window = audio[left:right]
        if not np.any(window) or float(np.sqrt(np.mean(window.astype(np.float64) ** 2))) < 1e-4:
            continue
        segments, _ = engine.transcribe(window, language=language, task="transcribe", beam_size=5,
            temperature=(0.0, 0.2, 0.4), compression_ratio_threshold=2.6,
            without_timestamps=True, word_timestamps=False, vad_filter=False, condition_on_previous_text=False,
            no_speech_threshold=0.95, max_new_tokens=224)
        segments = list(segments)
        text = "".join(s.text for s in segments).strip()
        if not text:
            continue
        features = aligner.feature_extractor(window)
        aligned = aligner.find_alignment(tokenizer, [tokenizer.encode(text)], aligner.encode(features), len(window) // 160)[0]
        valid = repair_word_spans(aligned, len(window) / 16000)
        owned = [w for w in valid if start <= left + (w["start"] + w["end"]) * 8000 < end]
        if valid and not owned:
            # Alignment succeeded, but all words belong to a neighbour's
            # interval. Falling back to the whole text would duplicate it.
            continue
        parts = split_words(owned, language)
        if not parts:
            # Keep hard-to-align vocalization text for manual timing review.
            parts = [{"start": (start - left) / 16000, "end": (end - left) / 16000, "text": text}]
        for part in parts:
            # Midpoint assigns text ownership, but context timestamps may still
            # cross the seam. Bound the displayed span to its owning interval.
            item = {**part, "start": max(start / 16000, part["start"] + left / 16000),
                "end": min(end / 16000, part["end"] + left / 16000),
                "avg_logprob": min(s.avg_logprob for s in segments), "no_speech_prob": max(s.no_speech_prob for s in segments),
                "alignment_review": True}
            if (results and is_punct_only(item["text"]) and has_content(results[-1]["text"])
                    and item["start"] - results[-1]["end"] <= 0.5):
                results[-1]["text"] += item["text"]
                results[-1]["end"] = max(results[-1]["end"], min(item["end"], results[-1]["end"] + 0.15))
                continue
            results.append(item)
    return results
