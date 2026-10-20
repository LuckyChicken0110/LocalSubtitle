"""Text-only Japanese decoder plus a separate, compatible Whisper aligner.

The two-layer anime model inherits invalid 32-layer attention-head indices.
Never invoke its native word alignment or invent replacement head indices.
"""
import numpy as np
from faster_whisper.tokenizer import Tokenizer
from .segmenting import split_words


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
        valid = [dict(word=w["word"], start=max(0.0, float(w["start"])), end=min(len(window) / 16000, float(w["end"]))) for w in aligned]
        valid = [w for w in valid if w["end"] > w["start"] and start <= left + (w["start"] + w["end"]) * 8000 < start + stride]
        parts = split_words(valid, language)
        if not parts:
            # Keep hard-to-align vocalization text for manual timing review.
            parts = [{"start": (start - left) / 16000, "end": (min(start + stride, len(audio)) - left) / 16000, "text": text}]
        for part in parts:
            results.append({**part, "start": part["start"] + left / 16000, "end": part["end"] + left / 16000,
                "avg_logprob": min(s.avg_logprob for s in segments), "no_speech_prob": max(s.no_speech_prob for s in segments),
                "alignment_review": True})
    return results
