"""Optional 3-stem cinematic audio separator (BandIt-v2 ONNX or MERL MRX INT8 ONNX).

Splits mono audio into music, dialogue (speech), and effects (sfx) stems using
only NumPy STFT/iSTFT and ONNX Runtime (no PyTorch dependency).

- BandIt-v2 (`bandit-spectral.onnx` + `window.f32`, 48 kHz, 15s chunks):
  SOTA CDX23 cinematic separator (~99 dB pure singing / SFX rejection, preserves
  crying/sighs/screams/laughter). Uses CUDA with a strict 5 GiB VRAM cap when
  device='cuda' and falls back safely to CPU.
- MRX (`mrx.int8.onnx`, 44.1 kHz, 20s chunks):
  Lightweight CPU fallback (~30 MiB, MIT).

For recognition we pass ``mix - music`` (removing BGM music while preserving
human vocalizations), and use stem energy drops together with AST vocalization
scores to reject pure background singing/music and pure SFX.
"""
from __future__ import annotations
import gc
from pathlib import Path
import numpy as np

SAMPLE_RATE = 44100
BANDIT_SAMPLE_RATE = 48000
HOP_LENGTH = 256
FFT_SIZES = (1024, 2048, 8192)
_WINDOWS = {
    n: (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n, dtype=np.float64) / n)).astype(np.float32)
    for n in FFT_SIZES
}

BANDIT_SEG_LEN = 15 * BANDIT_SAMPLE_RATE
BANDIT_OVERLAP = 1 * BANDIT_SAMPLE_RATE
BANDIT_N_FFT = 2048
BANDIT_HOP = 512


def separator_kind(folder: Path) -> str:
    folder = Path(folder)
    if (folder / "bandit-spectral.onnx").is_file() and (folder / "window.f32").is_file():
        return "bandit-v2"
    if (folder / "mrx.int8.onnx").is_file():
        return "mrx"
    raise ValueError("去 BGM 分离模型不完整；请选择含 bandit-spectral.onnx(+window.f32) 或 mrx.int8.onnx 的目录")


def separator_sample_rate(folder: Path) -> int:
    return BANDIT_SAMPLE_RATE if separator_kind(folder) == "bandit-v2" else SAMPLE_RATE


def stft_ortho(audio: np.ndarray, n_fft: int) -> np.ndarray:
    pad = n_fft // 2
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    mode = "reflect" if len(x) > pad else "constant"
    padded = np.pad(x, (pad, pad), mode=mode)
    n_frames = 1 + (len(padded) - n_fft) // HOP_LENGTH
    frames = np.lib.stride_tricks.sliding_window_view(padded, n_fft)[::HOP_LENGTH][:n_frames]
    return (np.fft.rfft(frames * _WINDOWS[n_fft], n=n_fft, axis=1).T / np.sqrt(n_fft)).astype(np.complex64)


def istft_ortho(spec: np.ndarray, n_fft: int, length: int) -> np.ndarray:
    n_frames = spec.shape[1]
    pad = n_fft // 2
    full_len = (n_frames - 1) * HOP_LENGTH + n_fft
    win = _WINDOWS[n_fft]
    frames = np.fft.irfft(spec.T * np.sqrt(n_fft), n=n_fft, axis=1).astype(np.float32) * win
    out = np.zeros(full_len, dtype=np.float64)
    norm = np.zeros(full_len, dtype=np.float64)
    win_sq = win.astype(np.float64) ** 2
    for i in range(n_frames):
        pos = i * HOP_LENGTH
        out[pos:pos + n_fft] += frames[i]
        norm[pos:pos + n_fft] += win_sq
    valid = norm > 1e-8
    out[valid] /= norm[valid]
    return out[pad:pad + length].astype(np.float32)


def _stft_bandit(x: np.ndarray, win: np.ndarray, win_norm: float) -> np.ndarray:
    pad = BANDIT_N_FFT // 2
    padded = np.pad(x.astype(np.float32), (pad, pad), mode="reflect")
    n_frames = 1 + (len(padded) - BANDIT_N_FFT) // BANDIT_HOP
    frames = np.lib.stride_tricks.sliding_window_view(padded, BANDIT_N_FFT)[::BANDIT_HOP][:n_frames]
    spec = np.fft.rfft(frames * win, n=BANDIT_N_FFT, axis=1).T / win_norm
    return np.stack([spec.real, spec.imag], axis=-1).astype(np.float32)


def _istft_bandit(ri: np.ndarray, win: np.ndarray, win_norm: float, length: int) -> np.ndarray:
    spec = (ri[..., 0] + 1j * ri[..., 1]) * win_norm
    n_frames = spec.shape[1]
    pad = BANDIT_N_FFT // 2
    full_len = (n_frames - 1) * BANDIT_HOP + BANDIT_N_FFT
    frames = np.fft.irfft(spec.T, n=BANDIT_N_FFT, axis=1).astype(np.float32) * win
    out = np.zeros(full_len, dtype=np.float64)
    norm = np.zeros(full_len, dtype=np.float64)
    win_sq = win.astype(np.float64) ** 2
    for i in range(n_frames):
        pos = i * BANDIT_HOP
        out[pos:pos + BANDIT_N_FFT] += frames[i]
        norm[pos:pos + BANDIT_N_FFT] += win_sq
    valid = norm > 1e-8
    out[valid] /= norm[valid]
    return out[pad:pad + length].astype(np.float32)


def resample_audio(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """Bandlimited FFT resampling for clean 48/44.1 kHz <-> 16 kHz conversion."""
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    if src_sr == dst_sr or len(x) == 0:
        return x.copy()
    dst_len = max(1, round(len(x) * dst_sr / src_sr))
    spec = np.fft.rfft(x.astype(np.float64))
    out_spec = np.zeros(dst_len // 2 + 1, dtype=np.complex128)
    n = min(len(spec), len(out_spec))
    out_spec[:n] = spec[:n]
    return (np.fft.irfft(out_spec, n=dst_len) * (dst_len / len(x))).astype(np.float32)


def _rms_db(audio: np.ndarray) -> float:
    if len(audio) == 0:
        return -140.0
    rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))
    return float(20.0 * np.log10(max(rms, 1e-7)))


def stem_metrics_for_span(mix: np.ndarray, stems: dict[str, np.ndarray],
                          start_s: float, end_s: float, sample_rate: int = SAMPLE_RATE) -> dict[str, float]:
    s = max(0, int(round(start_s * sample_rate)))
    e = min(len(mix), int(round(end_s * sample_rate)))
    if e <= s:
        return {"mix_db": -140.0, "dialogue_db": -140.0, "music_db": -140.0, "effects_db": -140.0, "dialogue_drop_db": 0.0}
    mix_db = _rms_db(mix[s:e])
    dlg_db = _rms_db(stems["dialogue"][s:e])
    mus_db = _rms_db(stems["music"][s:e])
    sfx_db = _rms_db(stems["effects"][s:e])
    return {
        "mix_db": round(mix_db, 2),
        "dialogue_db": round(dlg_db, 2),
        "music_db": round(mus_db, 2),
        "effects_db": round(sfx_db, 2),
        "dialogue_drop_db": round(mix_db - dlg_db, 2),
    }


class BgmSeparator:
    """Unified 3-stem separator supporting BandIt-v2 (GPU/CPU) and MRX (CPU)."""

    def __init__(self, folder: Path, device: str = "cpu", gpu_mem_limit_gb: int = 5):
        import onnxruntime as ort
        self.folder = Path(folder)
        self.kind = separator_kind(self.folder)
        self.sample_rate = BANDIT_SAMPLE_RATE if self.kind == "bandit-v2" else SAMPLE_RATE
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        if self.kind == "bandit-v2":
            self.window = np.fromfile(str(self.folder / "window.f32"), dtype="<f4")
            self.window_norm = float(np.linalg.norm(self.window))
            providers: list = ["CPUExecutionProvider"]
            if device == "cuda" and "CUDAExecutionProvider" in ort.get_available_providers():
                providers = [
                    ("CUDAExecutionProvider", {
                        "device_id": 0,
                        "arena_extend_strategy": "kSameAsRequested",
                        "gpu_mem_limit": gpu_mem_limit_gb * 1024 * 1024 * 1024,
                        "cudnn_conv_algo_search": "HEURISTIC",
                    }),
                    "CPUExecutionProvider",
                ]
            self.session = ort.InferenceSession(str(self.folder / "bandit-spectral.onnx"),
                                                sess_options=options, providers=providers)
        else:
            self.session = ort.InferenceSession(str(self.folder / "mrx.int8.onnx"),
                                                sess_options=options, providers=["CPUExecutionProvider"])

    def close(self) -> None:
        """Explicitly release ONNX session and GPU memory before loading Whisper."""
        if getattr(self, "session", None) is not None:
            del self.session
            self.session = None
            gc.collect()

    def _separate_mrx_chunk(self, mono_44k: np.ndarray) -> dict[str, np.ndarray]:
        rms = float(np.sqrt(np.mean(mono_44k.astype(np.float64) ** 2)))
        if rms < 1e-7:
            z = np.zeros_like(mono_44k, dtype=np.float32)
            return {"music": z, "dialogue": z.copy(), "effects": z.copy()}
        target_rms = 10.0 ** (-27.0 / 20.0)
        scale = target_rms / rms
        x = (mono_44k * scale).astype(np.float32)
        specs = {n: stft_ortho(x, n) for n in FFT_SIZES}
        feed = {f"mag_{n}": np.abs(specs[n])[None].astype(np.float32) for n in FFT_SIZES}
        masks = self.session.run(None, feed)
        names = ("music", "dialogue", "effects")
        out = {name: np.zeros(len(x), dtype=np.float64) for name in names}
        for idx, name in enumerate(names):
            for n, mask in zip(FFT_SIZES, masks):
                out[name] += istft_ortho(specs[n] * mask[0, idx], n, len(x))
        return {k: (v / scale).astype(np.float32) for k, v in out.items()}

    def _separate_bandit(self, mono_48k: np.ndarray) -> dict[str, np.ndarray]:
        x = np.asarray(mono_48k, dtype=np.float32).reshape(-1)
        n = len(x)
        step = BANDIT_SEG_LEN - BANDIT_OVERLAP
        acc = {k: np.zeros(n, dtype=np.float64) for k in ("dialogue", "music", "effects")}
        weights = np.zeros(n, dtype=np.float64)
        pos = 0
        while pos < n:
            end = min(n, pos + BANDIT_SEG_LEN)
            seg = x[pos:end]
            length = len(seg)
            if length < BANDIT_SEG_LEN:
                seg = np.pad(seg, (0, BANDIT_SEG_LEN - length))
            inp = _stft_bandit(seg, self.window, self.window_norm)[None, None]
            out = self.session.run(None, {"spectrum": inp})[0][0]
            part = {
                "dialogue": _istft_bandit(out[0], self.window, self.window_norm, BANDIT_SEG_LEN)[:length],
                "music": _istft_bandit(out[1], self.window, self.window_norm, BANDIT_SEG_LEN)[:length],
                "effects": _istft_bandit(out[2], self.window, self.window_norm, BANDIT_SEG_LEN)[:length],
            }
            w = np.ones(length, dtype=np.float64)
            if pos > 0:
                fade = min(BANDIT_OVERLAP, length)
                w[:fade] *= np.linspace(0.0, 1.0, fade)
            if end < n:
                fade = min(BANDIT_OVERLAP, length)
                w[length - fade:] *= np.linspace(1.0, 0.0, fade)
            for k in acc:
                acc[k][pos:end] += part[k] * w
            weights[pos:end] += w
            if end == n:
                break
            pos += step
        return {k: (v / np.maximum(weights, 1e-8)).astype(np.float32) for k, v in acc.items()}

    def separate(self, mono: np.ndarray) -> dict[str, np.ndarray]:
        if self.kind == "bandit-v2":
            return self._separate_bandit(mono)
        x = np.asarray(mono, dtype=np.float32).reshape(-1)
        chunk = 20 * SAMPLE_RATE
        if len(x) <= chunk:
            return self._separate_mrx_chunk(x)
        overlap = 2 * SAMPLE_RATE
        step = chunk - overlap
        n = len(x)
        acc = {k: np.zeros(n, dtype=np.float64) for k in ("music", "dialogue", "effects")}
        weights = np.zeros(n, dtype=np.float64)
        pos = 0
        while pos < n:
            end = min(n, pos + chunk)
            part = self._separate_mrx_chunk(x[pos:end])
            length = end - pos
            w = np.ones(length, dtype=np.float64)
            if pos > 0:
                fade = min(overlap, length)
                w[:fade] *= np.linspace(0.0, 1.0, fade)
            if end < n:
                fade = min(overlap, length)
                w[length - fade:] *= np.linspace(1.0, 0.0, fade)
            for k in acc:
                acc[k][pos:end] += part[k] * w
            weights[pos:end] += w
            if end == n:
                break
            pos += step
        return {k: (v / np.maximum(weights, 1e-8)).astype(np.float32) for k, v in acc.items()}

    def remove_music(self, mono: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Return (music-removed 16 kHz audio, native-rate stems) preserving vocalizations."""
        stems = self.separate(mono)
        no_music = (np.asarray(mono, dtype=np.float32) - stems["music"]).astype(np.float32)
        return resample_audio(no_music, self.sample_rate, 16000), stems
