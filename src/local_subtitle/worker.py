"""Inference entry point; no GUI imports and no implicit model download."""
import json
from pathlib import Path
import sys


def main(request_path):
    from .recognition.resources import inspect_model
    request = json.loads(Path(request_path).read_text(encoding="utf-8"))
    if request.get("device") == "cuda":
        from .recognition.cuda_runtime import configure_cuda
        root = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parents[2]
        configure_cuda(root / "resources/cuda")
    stems_native = None
    mix_native = None
    sep_sr = 44100

    def output(results, analyze=True):
        if analyze and request.get("event_model_path"):
            from .recognition.audio_events import analyze_results
            results = analyze_results(results, original_16k, Path(request["event_model_path"]))
        if analyze and stems_native is not None and mix_native is not None:
            from .recognition.bgm_separator import stem_metrics_for_span
            from .recognition.audio_events import apply_separator_evidence
            for result in results:
                metrics = stem_metrics_for_span(mix_native, stems_native, float(result["start"]), float(result["end"]), sample_rate=sep_sr)
                existing = result.get("audio_event", {"action": "review", "reason": "", "vocalization": 0.0})
                result["audio_event"] = apply_separator_evidence(existing, metrics)
        text = json.dumps(results, ensure_ascii=True)
        if request.get("_result_path"):
            Path(request["_result_path"]).write_text(text, encoding="utf-8")
        else:
            sys.stdout.write(text)
    inspect_model(Path(request["model_path"]))
    device = request["device"]
    if device not in ("cpu", "cuda") or request["language"] not in ("zh", "ja", "en", "ko"):
        raise ValueError("Invalid device or language")
    # Exact digital silence has no vocalization to preserve. Avoid generating
    # language from it; do not extend this to a broad amplitude cutoff.
    from faster_whisper.audio import decode_audio
    import numpy as np
    if request.get("separator_model_path"):
        from .recognition.bgm_separator import BgmSeparator, separator_sample_rate, resample_audio
        sep_path = Path(request["separator_model_path"])
        sep_sr = separator_sample_rate(sep_path)
        mix_native = decode_audio(request["audio"], sampling_rate=sep_sr)
        if not np.any(mix_native):
            output([], analyze=False)
            return
        original_16k = resample_audio(mix_native, sep_sr, 16000)
        # Run separator and explicitly release its VRAM before loading Whisper.
        separator = BgmSeparator(sep_path, device=device)
        try:
            audio, stems_native = separator.remove_music(mix_native)
        finally:
            separator.close()
            del separator
    else:
        audio = decode_audio(request["audio"], sampling_rate=16000)
        original_16k = audio
        if not np.any(audio):
            output([], analyze=False)
            return
    from faster_whisper import WhisperModel
    engine = WhisperModel(request["model_path"], device=device, compute_type="int8" if device == "cpu" else "float16",
                          local_files_only=True, cpu_threads=4)
    if request.get("alignment_model_path"):
        from .recognition.forced_alignment import transcribe_with_aligner
        inspect_model(Path(request["alignment_model_path"]))
        aligner = WhisperModel(request["alignment_model_path"], device=device,
                               compute_type="int8" if device == "cpu" else "float16",
                               local_files_only=True, cpu_threads=4)
        output(transcribe_with_aligner(engine, aligner, audio, request["language"]))
        return
    segments, _ = engine.transcribe(audio, language=request["language"], task="transcribe", beam_size=5,
                                    temperature=(0.0, 0.2, 0.4), compression_ratio_threshold=2.6,
                                    condition_on_previous_text=False, vad_filter=False,
                                    word_timestamps=True, no_speech_threshold=0.8, log_prob_threshold=-1.5)
    from .recognition.segmenting import split_words
    results = []
    for segment in segments:
        words = [{"start": w.start, "end": w.end, "word": w.word} for w in segment.words or []]
        parts = split_words(words, request["language"]) if words else []
        if not parts:
            parts = [{"start": segment.start, "end": segment.end, "text": segment.text}]
        for part in parts:
            results.append({**part, "avg_logprob": segment.avg_logprob, "no_speech_prob": segment.no_speech_prob})
    output(results)


if __name__ == "__main__":
    main(sys.argv[1])
