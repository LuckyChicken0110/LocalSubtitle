"""Resolve official pinned evaluation wheel and compare process-local routes."""
import json
from pathlib import Path
import re
import subprocess
import httpx

root = Path(__file__).resolve().parents[1]
folder = root / "resources/eval-wheels"
with httpx.Client(trust_env=False, timeout=30) as client:
    response = client.get("https://download.pytorch.org/whl/cu128/torch/")
    response.raise_for_status()
    link = re.search(r'href="([^"]*torch-2.9.1[^\"]*cp312-cp312-win_amd64.whl[^\"]*)', response.text).group(1)
url, digest = link.split("#sha256=")
info = {"url": url, "sha256": digest, "routes": []}
for name, route in [("direct", ["--noproxy", "*"]), ("proxy", ["--proxy", "http://127.0.0.1:7897"])]:
    result = subprocess.run(["curl.exe", "-fL", "--ssl-revoke-best-effort", *route,
        "--range", "0-1048575", "--max-time", "25", "-sS", "-o", str(folder / f"torch-cuda-{name}.probe"),
        "-D", str(folder / f"torch-cuda-{name}.headers"), "-w", "%{speed_download}", url], capture_output=True, text=True)
    info["routes"].append({"name": name, "exit_code": result.returncode, "bytes_per_second": result.stdout,
                           "error": result.stderr})
    headers = (folder / f"torch-cuda-{name}.headers").read_text()
    size = re.search(r"content-range:\s*bytes\s+\d+-\d+/(\d+)", headers, re.I)
    if size:
        info["size"] = int(size.group(1))
(folder / "torch-cuda-source.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
print(json.dumps(info, indent=2))
