"""Create checked source/portable snapshots without private evaluation media."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import zipfile

root = Path(__file__).resolve().parents[1]
package = root / "release/LocalSubtitle"
release = package.parent
report_path = root / "evaluation/results/portable-current/report.json"
report = json.loads(report_path.read_text(encoding="utf-8"))
if report.get("status") != "passed":
    raise RuntimeError("Latest portable verification has not passed")
commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
for name in ("使用说明.md", "验证记录-2026-10-21.md", "声音专项验证-2026-10-21.md", "发声时标验证-2026-10-24.md"):
    shutil.copyfile(root / "docs" / name, package / name)
shutil.copyfile(report_path, package / "验证结果.json")
shutil.copyfile(root / "THIRD_PARTY_NOTICES.md", package / "THIRD_PARTY_NOTICES.md")
(package / "build-info.json").write_text(json.dumps({"source_commit": commit,
    "exe_sha256": hashlib.file_digest((package / "LocalSubtitle.exe").open("rb"), "sha256").hexdigest(),
    "verification": "验证结果.json", "quality_acceptance": "incomplete; see 声音专项验证-2026-10-21.md"}, indent=2), encoding="utf-8")
source = release / "LocalSubtitle-source-0.1.0.zip"
subprocess.run(["git", "archive", "--format=zip", "--prefix=LocalSubtitle-source/", f"--output={source}", "HEAD"], cwd=root, check=True)
with zipfile.ZipFile(source) as archive:
    assert archive.testzip() is None
    assert not any(name.lower().endswith((".mp4", ".wav", ".ogg", ".parquet", ".part", ".bin", ".onnx")) for name in archive.namelist())
portable = release / "LocalSubtitle-Windows-0.1.0.zip"
partial = portable.with_suffix(".zip.partial")
files = sorted(path for path in package.rglob("*") if path.is_file())
assert not any(path.suffix.lower() in (".mp4", ".wav", ".ogg", ".parquet", ".part", ".partial") for path in files)
with zipfile.ZipFile(partial, "w", zipfile.ZIP_DEFLATED, compresslevel=3, allowZip64=True) as archive:
    for index, path in enumerate(files, 1):
        archive.write(path, str(Path("LocalSubtitle") / path.relative_to(package)))
        if index % 100 == 0:
            print(f"archived {index}/{len(files)}", flush=True)
with zipfile.ZipFile(partial) as archive:
    assert archive.testzip() is None
os.replace(partial, portable)
hashes = {}
for path in (portable, source):
    with path.open("rb") as stream:
        hashes[path.name] = {"bytes": path.stat().st_size, "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}
(release / "SHA256SUMS.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
print(json.dumps(hashes), flush=True)
