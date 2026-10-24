"""Text-only Japanese decoder plus a separate, compatible Whisper aligner.

The two-layer anime model inherits invalid 32-layer attention-head indices.
Never invoke its native word alignment or invent replacement head indices.
"""
import numpy as np
from faster_whisper.tokenizer import Tokenizer
from .segmenting import split_words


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


def transcribe_with_aligner(engine, aligner, audio, language):
    tokenizer = Tokenizer(aligner.hf_tokenizer, aligner.model.is_multilingual, task="transcribe", language=language)
    results = []
    # Each window owns its central interval. Context overlap is removed by time,
    # never by deleting equal strings (which could be genuine repeated sounds).
    stride, context = 12 * 16000, 16000
    for start in range(0, len(audio), stride):
        left = max(0, start - context)
        right = min(len(audio), start + stride + context)
        window = audio[left:right]
        if not np.any(window):
            continue
        segments, _ = engine.transcribe(window, language=language, task="transcribe", beam_size=5, temperature=0,
            without_timestamps=True, word_timestamps=False, vad_filter=False, condition_on_previous_text=False,
            no_speech_threshold=0.99, max_new_tokens=224)
        segments = list(segments)
        text = "".join(s.text for s in segments).strip()
        if not text:
            continue
        features = aligner.feature_extractor(window)
        aligned = aligner.find_alignment(tokenizer, [tokenizer.encode(text)], aligner.encode(features), len(window) // 160)[0]
        valid = repair_word_spans(aligned, len(window) / 16000)
        owned = [w for w in valid if start <= left + (w["start"] + w["end"]) * 8000 < start + stride]
        if valid and not owned:
            # Alignment succeeded, but all words belong to a neighbour's
            # interval. Falling back to the whole text would duplicate it.
            continue
        parts = split_words(owned, language)
        if not parts:
            # Keep hard-to-align vocalization text for manual timing review.
            parts = [{"start": (start - left) / 16000, "end": (min(start + stride, len(audio)) - left) / 16000, "text": text}]
        for part in parts:
            # Midpoint assigns text ownership, but context timestamps may still
            # cross the seam. Bound the displayed span to its owning interval.
            results.append({**part, "start": max(start / 16000, part["start"] + left / 16000),
                "end": min(min(start + stride, len(audio)) / 16000, part["end"] + left / 16000),
                "avg_logprob": min(s.avg_logprob for s in segments), "no_speech_prob": max(s.no_speech_prob for s in segments),
                "alignment_review": True})
    return results
