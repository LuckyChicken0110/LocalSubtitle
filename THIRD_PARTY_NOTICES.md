# Third-party components

This is a local development build. Licenses below apply separately to their components.

| Component | License / source |
|---|---|
| Python 3.12 | PSF; https://www.python.org/downloads/source/ |
| PySide6 / Qt 6.10.2 | LGPLv3 / GPL / commercial options; dynamically loaded shared libraries; https://code.qt.io/pyside/pyside-setup.git/ and https://download.qt.io/archive/qt/6.10/6.10.2/ |
| faster-whisper 1.2.1 | MIT; https://github.com/SYSTRAN/faster-whisper/tree/v1.2.1 |
| CTranslate2 | MIT; https://github.com/OpenNMT/CTranslate2 |
| Whisper / converted small weights | MIT; https://github.com/openai/whisper and https://huggingface.co/Systran/faster-whisper-small |
| FFmpeg shared build | Included LICENSE.txt is LGPLv3; https://github.com/BtbN/FFmpeg-Builds/releases/latest ; build recipes https://github.com/BtbN/FFmpeg-Builds ; upstream https://git.ffmpeg.org/ffmpeg.git |
| OpenH264 | BSD; https://github.com/cisco/openh264 |
| PyAV 16.1.0 | BSD; https://github.com/PyAV-Org/PyAV/tree/v16.1.0 |
| ONNX Runtime | MIT; https://github.com/microsoft/onnxruntime |
| NumPy | BSD; https://github.com/numpy/numpy |
| Hugging Face tokenizers | Apache-2.0; https://github.com/huggingface/tokenizers |
| huggingface-hub | Apache-2.0; https://github.com/huggingface/huggingface_hub |
| HTTPX | BSD; https://github.com/encode/httpx |
| Optional Japanese anime-whisper weights | MIT; litagin/anime-whisper (5,300h Galgame/anime speech), CT2 conversions flyfront/anime-whisper-faster (FP16) and quantumcookie/anime-whisper-ct2-int8 (INT8) |
| Optional AST AudioSet weights | Xenova/ast-finetuned-audioset-10-10-0.4593; converted from MIT-licensed MIT/ast-finetuned-audioset-10-10-0.4593; auxiliary event classification only |
| Optional MRX 3-stem BGM separator | audiojs/mrx (`mrx.int8.onnx`), converted from MERL `merlresearch/cocktail-fork-separation` (MIT, Copyright 2023 Mitsubishi Electric Research Laboratories); LICENSE retained with weights |
| Optional BandIt-v2 3-stem BGM separator | MeeSii/bandit-v2-onnx (`bandit-spectral.onnx`, `window.f32`), converted from Zenodo 12701995 `checkpoint-multi.ckpt` by Karn Watcharasupat, Chih-Wei Wu, Iroro Orife (CC BY-SA 4.0 weights / Apache-2.0 code); licenses retained with weights |
| Optional Whisper large-v2 / large-v3 / large-v3-turbo weights | MIT; https://github.com/openai/whisper , Systran/faster-whisper-large-v2, Systran/faster-whisper-large-v3 and mobiuslabsgmbh/faster-whisper-large-v3-turbo |
| Optional llama.cpp (`llama-server` CUDA 12.4 build) | MIT; https://github.com/ggml-org/llama.cpp ; LICENSE retained in `resources/llama/` |
| Optional Sakura-7B-Qwen2.5-v1.0 GGUF (`sakura-7b-qwen2.5-v1.0-iq4xs.gguf`) | CC BY-NC-SA 4.0 (non-commercial use only); https://huggingface.co/SakuraLLM/Sakura-7B-Qwen2.5-v1.0-GGUF |
| Optional Qwen2.5-7B-Instruct-abliterated GGUF (`Qwen2.5-7B-Instruct-abliterated.Q4_K_M.gguf`) | Apache-2.0 (base Qwen2.5-7B-Instruct); https://huggingface.co/mradermacher/Qwen2.5-7B-Instruct-abliterated-GGUF |
| Optional NVIDIA cuBLAS / CUDA runtime | NVIDIA proprietary redistributable licenses, versions 12.9.2.10 / 12.9.79; vendor license and metadata retained in licenses/ when included; not covered by this project's MIT license |
| PyInstaller bootloader | GPL with distribution exception; https://github.com/pyinstaller/pyinstaller |

The FFmpeg executables are separate programs; the media/ directory contains the corresponding shared libraries. Qt and PySide6 remain dynamically loaded and are not merged into the application's source. Keep the full portable directory, licenses/ and this notice together. Corresponding vendor license texts are collected by the build script. The build records exact versions and FFmpeg configuration. No test video supplied by the user is included in the source snapshot or distributable.

Replacing these shared components with compatible builds is permitted under their respective licenses. Distribution beyond personal testing requires preserving the applicable notices and source availability obligations; exact source provenance for the mutable FFmpeg master build must be frozen before a public release.

Evaluation-only material: `evaluation/jnv-manifest.json` includes designated phrases from JNV v3 by Detai Xin, Shinnosuke Takamichi and Hiroshi Saruwatari, licensed CC BY-SA 4.0 (https://sites.google.com/site/shinnosuketakamichi/research-topics/jnv_corpus). That data file retains its source license separately from the application's MIT code. Audio is not distributed. Qwen3-ASR-0.6B / qwen-asr and PyTorch are isolated optional evaluation dependencies, not bundled application components; their original licenses continue to apply.

Evaluation-only JVNV v1 excerpts and interval-derived results in `evaluation/jvnv-*-2026-10-24.json` retain CC BY-SA 4.0 separately from the application's MIT code. Attribution: Detai Xin, Junfeng Jiang, Shinnosuke Takamichi, Yuki Saito, Akiko Aizawa, Hiroshi Saruwatari. Official source: https://sites.google.com/site/shinnosuketakamichi/research-topics/jvnv_corpus . Changes consist of selected script/interval excerpts, local hashes and model hypotheses/metrics. Original audio and archive are not redistributed.
