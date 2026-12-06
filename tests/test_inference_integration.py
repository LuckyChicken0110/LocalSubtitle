"""Real installed stack regression; optional only when the model is absent."""
from pathlib import Path
import threading
import wave
import pytest

ROOT = Path(__file__).parents[1]
MODEL = next(
    (ROOT / "resources/models" / name for name in ("whisper-small", "whisper-large-v3-turbo", "whisper-large-v2", "whisper-large-v3")
     if (ROOT / "resources/models" / name / "model.bin").exists()),
    ROOT / "resources/models/whisper-large-v2",
)
ANIME_MODEL = next(
    (ROOT / "resources/models" / name for name in ("anime-whisper-fp16", "anime-whisper-int8")
     if (ROOT / "resources/models" / name / "model.bin").exists()),
    ROOT / "resources/models/anime-whisper-fp16",
)


@pytest.mark.skipif(not (MODEL / "model.bin").exists(), reason="local Whisper model not installed")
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


@pytest.mark.skipif(not (ANIME_MODEL / "model.bin").exists() or not (MODEL / "model.bin").exists() or not (ROOT / "evaluation/audio/ja-anime/sample_1768.wav").exists(), reason="optional Japanese model/sample absent")
def test_anime_cpu_uses_separate_alignment_model():
    from local_subtitle.recognition.pipeline import run_worker
    result = run_worker({"audio": str(ROOT / "evaluation/audio/ja-anime/sample_1768.wav"),
                         "model_path": str(ANIME_MODEL),
                         "alignment_model_path": str(MODEL), "language": "ja", "device": "cpu"}, threading.Event())
    assert result
    assert all(c["end"] > c["start"] for c in result)
    assert max(c["end"] for c in result) > 0.1
    assert max(c["end"] for c in result) <= 3.1
    assert all(c.get("alignment_review") for c in result)


@pytest.mark.skipif(not (MODEL / "model.bin").exists() or not (ROOT / "resources/cuda/nvidia/cublas/bin/cublas64_12.dll").exists() or not (ROOT / "test.mp4").exists(), reason="optional CUDA runtime/model/user sample absent")
def test_optional_cuda_loader_enables_real_inference():
    import ctranslate2
    if ctranslate2.get_cuda_device_count() == 0:
        pytest.skip("no CUDA device")
    from local_subtitle.recognition.cuda_runtime import configure_cuda
    paths = configure_cuda(ROOT / "resources/cuda")
    assert paths
    from local_subtitle.recognition.pipeline import run_worker
    result = run_worker({"audio": str(ROOT / "test.mp4"), "model_path": str(MODEL), "language": "en", "device": "cuda"}, threading.Event())
    assert result
    assert any("Jarvis" in cue["text"] for cue in result)
