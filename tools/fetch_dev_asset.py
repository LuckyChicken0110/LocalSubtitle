"""Development-only ranged downloader with pinned size and SHA-256."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
from pathlib import Path
import subprocess

parser = argparse.ArgumentParser()
parser.add_argument("url")
parser.add_argument("size", type=int)
parser.add_argument("sha256")
parser.add_argument("target", type=Path)
parser.add_argument("--proxy", default="", help="HTTP proxy for these curl children only")
parser.add_argument("--revocation-best-effort", action="store_true", help="Windows: allow an unavailable certificate revocation server; keep certificate validation")
args = parser.parse_args()
target = args.target
target.parent.mkdir(parents=True, exist_ok=True)
chunk = 8 * 1024 * 1024
count = (args.size + chunk - 1) // chunk


def fetch(index):
    start, end = index * chunk, min((index + 1) * chunk, args.size) - 1
    part = target.with_name(target.name + f".{index:03}.part")
    if not part.exists() or part.stat().st_size != end - start + 1:
        route = ["--proxy", args.proxy] if args.proxy else ["--noproxy", "*"]
        tls = ["--ssl-revoke-best-effort"] if args.revocation_best_effort else []
        subprocess.run(["curl.exe", "-f", "-L", *route, *tls, "--retry", "3", "--max-time", "180",
                        "--range", f"{start}-{end}", "-sS", "-o", str(part), args.url], check=True)
    if part.stat().st_size != end - start + 1:
        raise RuntimeError(f"Incorrect range length: {index}")


with ThreadPoolExecutor(max_workers=12) as pool:
    futures = [pool.submit(fetch, i) for i in range(count)]
    for n, future in enumerate(as_completed(futures), 1):
        future.result()
        print(f"chunks {n}/{count}", flush=True)
digest = hashlib.sha256()
partial = target.with_name(target.name + ".assembled")
with partial.open("wb") as stream:
    for i in range(count):
        with target.with_name(target.name + f".{i:03}.part").open("rb") as source:
            while data := source.read(1024 * 1024):
                digest.update(data)
                stream.write(data)
if digest.hexdigest() != args.sha256:
    raise ValueError("SHA-256 mismatch")
partial.replace(target)
print("READY", target, digest.hexdigest(), flush=True)
