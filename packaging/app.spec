from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, copy_metadata

root = Path(SPECPATH).parent
data = collect_data_files('faster_whisper') + copy_metadata('faster-whisper')
binaries = collect_dynamic_libs('ctranslate2') + collect_dynamic_libs('onnxruntime')
analysis = Analysis([str(root / 'tools/entry.py')], pathex=[str(root / 'src')],
    binaries=binaries, datas=data, hiddenimports=['local_subtitle.worker', 'ctranslate2', 'onnxruntime'],
    hookspath=[], excludes=['tkinter', 'matplotlib', 'IPython', 'torch', 'transformers', 'pytest', 'pyarrow'])
pyz = PYZ(analysis.pure)
exe = EXE(pyz, analysis.scripts, [], exclude_binaries=True, name='LocalSubtitle',
    debug=False, bootloader_ignore_signals=False, strip=False, upx=False, console=False)
collect = COLLECT(exe, analysis.binaries, analysis.datas, strip=False, upx=False, name='LocalSubtitle')
