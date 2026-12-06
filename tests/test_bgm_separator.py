from pathlib import Path
import threading
import numpy as np
import pytest


def test_stft_istft_roundtrip_and_resample_preserve_signal():
    from local_subtitle.recognition.bgm_separator import FFT_SIZES, stft_ortho, istft_ortho, resample_audio
    rng = np.random.default_rng(42)
    signal = rng.standard_normal(44100).astype(np.float32)
    for n_fft in FFT_SIZES:
        reconstructed = istft_ortho(stft_ortho(signal, n_fft), n_fft, len(signal))
        assert np.max(np.abs(signal - reconstructed)) < 1e-4
    t = np.arange(44100, dtype=np.float32) / 44100.0
    tone = np.sin(2 * np.pi * 440.0 * t).astype(np.float32)
    down = resample_audio(tone, 44100, 16000)
    assert len(down) == 16000
    freqs = np.fft.rfftfreq(len(down), 1 / 16000)
    assert abs(freqs[np.argmax(np.abs(np.fft.rfft(down)))] - 440.0) < 2.0


def test_separator_evidence_rejects_pure_singing_or_sfx_but_protects_breath():
    from local_subtitle.recognition.audio_events import apply_separator_evidence
    from local_subtitle.recognition.pipeline import map_results
    from local_subtitle.domain import Clip

    # Pure background singing / SFX: >25 dB drop in dialogue stem, low AST vocalization -> exclude_candidate
    pure_bg = apply_separator_evidence(
        {"action": "review", "reason": "声音类型不明确", "vocalization": 0.005, "speech": 0.03},
        {"mix_db": -22.9, "dialogue_db": -64.6, "music_db": -29.4, "effects_db": -26.7, "dialogue_drop_db": 41.7},
    )
    assert pure_bg["action"] == "exclude_candidate"
    assert pure_bg["separator_non_dialogue"] is True
    cue = map_results(Clip("c", 0, 5000, "ja", 1), [{"start": 0, "end": 4, "text": "lyrics", "audio_event": pure_bg}], "separate")[0]
    assert cue.excluded is True

    # Unvoiced breath (e.g. ESC-50 breath): dialogue stem drops, but AST vocalization >= 0.1 protects it!
    breath = apply_separator_evidence(
        {"action": "keep", "reason": "检测到人物发声", "vocalization": 0.58, "speech": 0.01},
        {"mix_db": -24.4, "dialogue_db": -70.7, "music_db": -57.3, "effects_db": -24.4, "dialogue_drop_db": 46.3},
    )
    assert breath["action"] == "keep"
    assert not breath.get("separator_non_dialogue")

    # Real dialogue/vocalization: dialogue stem close to mix -> keep
    dialogue = apply_separator_evidence(
        {"action": "keep", "reason": "", "vocalization": 0.02, "speech": 0.78},
        {"mix_db": -20.0, "dialogue_db": -24.4, "music_db": -38.5, "effects_db": -24.1, "dialogue_drop_db": 4.4},
    )
    assert dialogue["action"] == "keep"


def test_inspect_separator_model_validates_weight_file(tmp_path):
    from local_subtitle.recognition.resources import inspect_separator_model
    from local_subtitle.recognition.bgm_separator import separator_sample_rate
    with pytest.raises(ValueError, match="分离模型"):
        inspect_separator_model(tmp_path)
    mrx_dir = tmp_path / "mrx"
    mrx_dir.mkdir()
    (mrx_dir / "mrx.int8.onnx").write_bytes(b"0" * 2048)
    assert inspect_separator_model(mrx_dir)["kind"] == "mrx"
    assert separator_sample_rate(mrx_dir) == 44100
    bandit_dir = tmp_path / "bandit"
    bandit_dir.mkdir()
    (bandit_dir / "bandit-spectral.onnx").write_bytes(b"0" * 2048)
    (bandit_dir / "window.f32").write_bytes(b"0" * 8192)
    assert inspect_separator_model(bandit_dir)["kind"] == "bandit-v2"
    assert separator_sample_rate(bandit_dir) == 48000


def test_device_preference_persists_across_restart(qtbot, tmp_path):
    from local_subtitle.ui.main_window import MainWindow
    data = tmp_path / "data"
    window = MainWindow(data_root=data)
    qtbot.addWidget(window)
    assert window.device.currentData() == "cpu"
    window.device.setCurrentIndex(window.device.findData("cuda"))
    restarted = MainWindow(data_root=data)
    qtbot.addWidget(restarted)
    assert restarted.device.currentData() == "cuda"


def test_ui_separator_model_toggle_and_persistence(qtbot, tmp_path, monkeypatch):
    from local_subtitle.ui import main_window as module
    monkeypatch.setattr(module, "__file__", str(tmp_path / "src/local_subtitle/ui/main_window.py"))
    sep_dir = tmp_path / "resources/models/bgm-separator"
    sep_dir.mkdir(parents=True)
    (sep_dir / "mrx.int8.onnx").write_bytes(b"x" * 2048)
    data = tmp_path / "data"
    window = module.MainWindow(data_root=data)
    qtbot.addWidget(window)
    assert window.separator_model_path.text() == str(sep_dir)
    window.bgm_mode.setCurrentIndex(window.bgm_mode.findData("separate"))
    window._save_preferences()
    restarted = module.MainWindow(data_root=data)
    qtbot.addWidget(restarted)
    assert restarted.bgm_mode.currentData() == "separate"
    assert restarted.separator_model_path.text() == str(sep_dir)
    restarted.clear_separator_model()
    assert restarted.separator_model_path.text() == ""
    assert restarted.bgm_mode.currentData() != "separate"


@pytest.mark.skipif(
    not (Path(__file__).parents[1] / "resources/models/bgm-separator/mrx.int8.onnx").exists()
    or not any((Path(__file__).parents[1] / "resources/models" / n / "model.bin").exists() for n in ("whisper-small", "whisper-large-v3-turbo", "whisper-large-v2", "whisper-large-v3"))
    or not (Path(__file__).parents[1] / "evaluation/audio/daisy-bell.ogg").exists(),
    reason="local MRX separator, whisper model, or daisy-bell fixture absent",
)
def test_real_mrx_separator_suppresses_pure_singing_and_keeps_vocalization(tmp_path):
    import wave
    from faster_whisper.audio import decode_audio
    from local_subtitle.domain import Clip
    from local_subtitle.recognition.pipeline import run_worker, map_results
    root = Path(__file__).parents[1]
    whisper_model = next(
        root / "resources/models" / n
        for n in ("whisper-small", "whisper-large-v3-turbo", "whisper-large-v2", "whisper-large-v3")
        if (root / "resources/models" / n / "model.bin").exists()
    )
    use_cuda = (root / "resources/cuda/nvidia/cublas/bin/cublas64_12.dll").exists() and whisper_model.name != "whisper-small"
    base_req = {
        "model_path": str(whisper_model),
        "event_model_path": str(root / "resources/models/audio-events"),
        "separator_model_path": str(root / "resources/models/bgm-separator"),
        "device": "cuda" if use_cuda else "cpu",
    }
    # Pure singing excerpt (20s-30s of daisy-bell; opening seconds contain narration).
    song = decode_audio(str(root / "evaluation/audio/daisy-bell.ogg"), sampling_rate=44100)[20 * 44100:30 * 44100]
    sing_wav = tmp_path / "pure_singing_10s.wav"
    with wave.open(str(sing_wav), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(44100)
        stream.writeframes((np.clip(song, -1, 1) * 32767).astype("<i2").tobytes())
    sing_res = run_worker({**base_req, "audio": str(sing_wav), "language": "en"}, threading.Event())
    sing_cues = map_results(Clip("sing", 0, 10000, "en", 0), sing_res, "separate")
    assert all(c.excluded for c in sing_cues)
    # ESC-50 breath: protected by AST vocalization even with MRX enabled.
    breath_audio = root / "evaluation/audio/esc50/1-18631-A-23.wav"
    if breath_audio.exists():
        breath_res = run_worker({**base_req, "audio": str(breath_audio), "language": "ja"}, threading.Event())
        breath_cues = map_results(Clip("breath", 0, 6000, "ja", 0), breath_res, "separate")
        assert any(c.text and not c.excluded for c in breath_cues)
