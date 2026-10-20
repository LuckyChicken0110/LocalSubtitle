"""Development-only fetch with ranged chunks and a pinned LFS SHA-256."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
from pathlib import Path
import subprocess

root = Path(__file__).resolve().parents[1] / "resources/models/whisper-small"
root.mkdir(parents=True, exist_ok=True)
url = "https://hf-mirror.com/Systran/faster-whisper-small/resolve/main/"
total = 483546902
chunk = 8 * 1024 * 1024


def fetch(index):
    start, end = index * chunk, min((index + 1) * chunk, total) - 1
    part = root / f"chunk-{index:03}.part"
    if not part.exists() or part.stat().st_size != end - start + 1:
        subprocess.run(["curl.exe", "-f", "-L", "--noproxy", "*", "--retry", "3", "--max-time", "180",
                        "--range", f"{start}-{end}", "-sS", "-o", str(part), url + "model.bin"], check=True)
    if part.stat().st_size != end - start + 1:
        raise RuntimeError(f"Incorrect range length: {index}")
    return part


count = (total + chunk - 1) // chunk
with ThreadPoolExecutor(max_workers=12) as pool:
    futures = [pool.submit(fetch, i) for i in range(count)]
    for n, future in enumerate(as_completed(futures), 1):
        future.result()
        print(f"chunks {n}/{count}", flush=True)
digest = hashlib.sha256()
partial = root / "model.bin.assembled"
with partial.open("wb") as out:
    for i in range(count):
        with (root / f"chunk-{i:03}.part").open("rb") as source:
            while data := source.read(1024 * 1024):
                digest.update(data)
                out.write(data)
assert digest.hexdigest() == "3e305921506d8872816023e4c273e75d2419fb89b24da97b4fe7bce14170d671"
partial.replace(root / "model.bin")
for name in ["config.json", "tokenizer.json", "vocabulary.txt", "README.md"]:
    subprocess.run(["curl.exe", "-f", "-L", "--noproxy", "*", "--retry", "2", "--max-time", "60", "-sS", "-o", str(root / name), url + name], check=True)
print("MODEL_READY verified sha256", digest.hexdigest(), flush=True)
