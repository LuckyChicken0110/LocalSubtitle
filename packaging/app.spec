from pathlib import Path
import ssl
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, copy_metadata

root = Path(SPECPATH).parent
data = collect_data_files('faster_whisper') + copy_metadata('faster-whisper')
assets_dir = root / 'src/local_subtitle/assets'
if assets_dir.is_dir():
    data.append((str(assets_dir), 'local_subtitle/assets'))
codex_cas = Path(ssl.__file__).with_name('codex-rejected-cas.pem')
if codex_cas.is_file():
    data.append((str(codex_cas), '.'))
binaries = collect_dynamic_libs('ctranslate2') + collect_dynamic_libs('onnxruntime')
analysis = Analysis([str(root / 'tools/entry.py')], pathex=[str(root / 'src')],
    binaries=binaries, datas=data, hiddenimports=['local_subtitle.worker', 'ctranslate2', 'onnxruntime'],
    hookspath=[], runtime_hooks=[str(root / 'packaging/rthook_ssl.py')],
    excludes=['tkinter', 'matplotlib', 'IPython', 'torch', 'transformers', 'pytest', 'pyarrow'])
pyz = PYZ(analysis.pure)
icon_file = assets_dir / 'icon.ico'
exe = EXE(pyz, analysis.scripts, [], exclude_binaries=True, name='LocalSubtitle',
    icon=str(icon_file) if icon_file.is_file() else None,
    debug=False, bootloader_ignore_signals=False, strip=False, upx=False, console=False)
collect = COLLECT(exe, analysis.binaries, analysis.datas, strip=False, upx=False, name='LocalSubtitle')
