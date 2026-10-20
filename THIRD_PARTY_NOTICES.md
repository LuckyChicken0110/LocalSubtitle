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
| PyInstaller bootloader | GPL with distribution exception; https://github.com/pyinstaller/pyinstaller |

The FFmpeg executables are separate programs; the media/ directory contains the corresponding shared libraries. Qt and PySide6 remain dynamically loaded and are not merged into the application's source. Keep the full portable directory, licenses/ and this notice together. Corresponding vendor license texts are collected by the build script. The build records exact versions and FFmpeg configuration. No test video supplied by the user is included in the source snapshot or distributable.

Replacing these shared components with compatible builds is permitted under their respective licenses. Distribution beyond personal testing requires preserving the applicable notices and source availability obligations; exact source provenance for the mutable FFmpeg master build must be frozen before a public release.
