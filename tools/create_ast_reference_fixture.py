"""Generate an independent numerical fixture from official Transformers source.

Development only. Reads the inspected v4.57.1 audio_utils.py downloaded under
resources/downloads/. Extracts the required pure NumPy functions, without importing
or modifying production feature extraction. Upstream is Apache-2.0.
"""
import ast
import hashlib
from pathlib import Path
import warnings
import numpy as np

root = Path(__file__).resolve().parents[1]
source = (root / "resources/downloads/audio-utils-reference.py").read_text(encoding="utf-8")
names = {"hertz_to_mel", "mel_to_hertz", "_create_triangular_filter_bank", "mel_filter_bank", "window_function", "spectrogram"}
tree = ast.parse(source)
nodes = [ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)]
nodes += [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
namespace = {"np": np, "warnings": warnings}
exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), "official_ast_reference", "exec"), namespace)
times = np.arange(16000, dtype=np.float64) / 16000
waveform = (0.1 * np.sin(2 * np.pi * 440 * times) + 0.03 * np.sin(2 * np.pi * 1300 * times)).astype(np.float32)
waveform[6000:9000] = 0
filters = namespace["mel_filter_bank"](257, 128, 20, 8000, 16000, mel_scale="kaldi", triangularize_in_mel_space=True)
window = namespace["window_function"](400, "hann", periodic=False)
features = namespace["spectrogram"](waveform, window, frame_length=400, hop_length=160, fft_length=512, power=2.0,
    center=False, preemphasis=0.97, mel_filters=filters, log_mel="log", mel_floor=1.192092955078125e-7, remove_dc_offset=True).T
features = np.pad(features, ((0, 1024 - len(features)), (0, 0)))
features = ((features + 4.2677393) / (4.5689974 * 2)).astype(np.float32)
folder = root / "tests/fixtures"
folder.mkdir(exist_ok=True)
np.savez_compressed(folder / "ast-reference.npz", waveform=waveform, features=features)
(folder / "ast-reference-source.txt").write_text(
    "Transformers v4.57.1 audio_utils.py (Apache-2.0)\nhttps://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/audio_utils.py\n"
    + "Downloaded source SHA-256: " + hashlib.sha256(source.encode()).hexdigest() + "\n", encoding="utf-8")
print("Saved independent AST reference fixture", features.shape)
