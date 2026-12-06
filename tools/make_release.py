"""Build a clean GitHub Release zip (app + FFmpeg + llama-server, excluding CUDA & large weights)."""
from __future__ import annotations
import hashlib
import os
from pathlib import Path
import sys
import zipfile


EXCLUDED_PREFIXES = (
    "resources/cuda/",
    "resources/models/",
)
FORBIDDEN_SUFFIXES = (".mp4", ".wav", ".ogg", ".parquet", ".part", ".partial", ".gguf", ".bin")
ALLOWED_ONNX_PREFIX = "_internal/faster_whisper/assets/"
GITHUB_ASSET_LIMIT = 2 * 1024 * 1024 * 1024  # 2 GiB


def build_release_zip(version: str = "1.0.0") -> tuple[Path, Path]:
    root = Path(__file__).resolve().parents[1]
    package = root / "release/LocalSubtitle"
    if not (package / "LocalSubtitle.exe").is_file():
        raise FileNotFoundError(f"Portable build missing: {package / 'LocalSubtitle.exe'}")

    out_dir = package.parent
    zip_path = out_dir / f"LocalSubtitle-Windows-x64-v{version}.zip"
    tmp_path = zip_path.with_suffix(".zip.partial")

    files: list[tuple[Path, str]] = []
    for path in sorted(package.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(package).as_posix()
        if any(rel.startswith(prefix) for prefix in EXCLUDED_PREFIXES):
            continue
        if path.suffix.lower() in FORBIDDEN_SUFFIXES or (path.suffix.lower() == ".onnx" and not rel.startswith(ALLOWED_ONNX_PREFIX)):
            raise RuntimeError(f"Unexpected large/media artifact in core release zip: {rel}")
        files.append((path, f"LocalSubtitle/{rel}"))

    with zipfile.ZipFile(tmp_path, "w", zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as zf:
        for idx, (src, arcname) in enumerate(files, 1):
            zf.write(src, arcname)
            if idx % 200 == 0 or idx == len(files):
                print(f"archived {idx}/{len(files)}", flush=True)

    with zipfile.ZipFile(tmp_path) as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"Corrupt zip entry: {bad}")

    size = tmp_path.stat().st_size
    if size >= GITHUB_ASSET_LIMIT:
        raise RuntimeError(f"Release zip exceeds GitHub 2 GiB asset limit: {size / 1048576:.1f} MiB")

    os.replace(tmp_path, zip_path)
    sha = hashlib.file_digest(zip_path.open("rb"), "sha256").hexdigest()
    sums_path = out_dir / f"SHA256SUMS-v{version}.txt"
    sums_path.write_text(f"{sha}  {zip_path.name}\n", encoding="utf-8")
    print(f"READY: {zip_path.name} ({size / 1048576:.1f} MiB) sha256={sha}", flush=True)
    return zip_path, sums_path


if __name__ == "__main__":
    ver = sys.argv[1] if len(sys.argv) > 1 else "1.0.0"
    build_release_zip(ver)
