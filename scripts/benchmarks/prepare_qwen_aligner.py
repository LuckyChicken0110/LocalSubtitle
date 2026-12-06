"""Fetch pinned aligner support files and compare weight download routes."""
import hashlib
import json
from pathlib import Path
import subprocess
import httpx

root = Path(__file__).resolve().parents[1]
folder = root / "resources/models/qwen3-forced-aligner-0.6b"
metadata = json.loads((folder / "source-api.json").read_text(encoding="utf-8"))
base = f"https://hf-mirror.com/Qwen/Qwen3-ForcedAligner-0.6B/resolve/{metadata['sha']}/"
with httpx.Client(trust_env=False, timeout=60, follow_redirects=True) as client:
    for entry in metadata["siblings"]:
        name = entry["rfilename"]
        if name == "model.safetensors" or name == ".gitattributes":
            continue
        data = client.get(base + name)
        data.raise_for_status()
        content = data.content
        assert len(content) == entry["size"]
        assert hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest() == entry["blobId"]
        (folder / name).write_bytes(content)
url = base + "model.safetensors"
routes = []
for name, options in [("direct", ["--noproxy", "*"]), ("proxy", ["--proxy", "http://127.0.0.1:7897"])]:
    result = subprocess.run(["curl.exe", "-fL", *options, "--ssl-revoke-best-effort", "--max-time", "20",
        "--range", "0-1048575", "-sS", "-o", str(folder / f"{name}.probe"), "-w", "%{speed_download}", url],
        capture_output=True, text=True)
    routes.append({"name": name, "exit_code": result.returncode, "bytes_per_second": result.stdout, "error": result.stderr})
report = {"revision": metadata["sha"], "url": url, "routes": routes,
          "weights": next(entry for entry in metadata["siblings"] if entry["rfilename"] == "model.safetensors")}
(folder / "download-routes.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report, indent=2))
