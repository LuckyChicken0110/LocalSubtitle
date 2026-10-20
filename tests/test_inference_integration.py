"""Real installed stack regression; optional only when the model is absent."""
from pathlib import Path
import threading
import wave
import pytest

ROOT = Path(__file__).parents[1]
MODEL = ROOT / "resources/models/whisper-small"


@pytest.mark.skipif(not (MODEL / "model.bin").exists(), reason="local small model not installed")
def test_real_cpu_worker_accepts_generated_pcm_audio(tmp_path):
    from local_subtitle.recognition.pipeline import run_worker
    audio = tmp_path / "silence.wav"
    with wave.open(str(audio), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(16000)
        stream.writeframes(b"\0\0" * 16000)
    result = run_worker({"audio": str(audio), "model_path": str(MODEL), "language": "en", "device": "cpu"}, threading.Event())
    assert result == []


@pytest.mark.skipif(not (ROOT / "resources/models/anime-whisper-int8/model.bin").exists() or not (ROOT / "evaluation/audio/ja-anime/sample_1768.wav").exists(), reason="optional Japanese model/sample absent")
def test_anime_cpu_uses_separate_alignment_model():
    from local_subtitle.recognition.pipeline import run_worker
    result = run_worker({"audio": str(ROOT / "evaluation/audio/ja-anime/sample_1768.wav"),
                         "model_path": str(ROOT / "resources/models/anime-whisper-int8"),
                         "alignment_model_path": str(MODEL), "language": "ja", "device": "cpu"}, threading.Event())
    assert result
    assert all(c["end"] > c["start"] for c in result)
    assert max(c["end"] for c in result) > 0.1
    assert max(c["end"] for c in result) <= 3.1
    assert all(c.get("alignment_review") for c in result)
