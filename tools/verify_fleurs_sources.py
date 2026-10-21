"""Complete cached source ranges and verify official FLEURS LFS SHA-256s."""
import hashlib
import json
from pathlib import Path
import re
import shutil
import httpx
import pyarrow.parquet as pq
from local_subtitle.storage import atomic_write

root = Path(__file__).resolve().parents[1]
assets = root / "evaluation/audio/fleurs"
verified = assets / "verified-source"
verified.mkdir(exist_ok=True)
report = []
with httpx.Client(trust_env=False, follow_redirects=True, timeout=90) as client:
    for code in ("zh", "ja", "en", "ko"):
        metadata_path = assets / code / "samples.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        info = metadata["source_lfs"]
        expected, size = info["oid"], info["size"]
        destination = root / "evaluation/audio/fleurs-ko.parquet" if code == "ko" else verified / f"{code}.parquet"
        gaps_bytes = 0
        if not destination.exists():
            url = f"https://hf-mirror.com/datasets/google/fleurs/resolve/{metadata['revision']}/{metadata['source_path']}"
            cache = assets / "range-cache" / hashlib.sha256(url.encode()).hexdigest()
            spans = []
            for part in cache.glob("*.part"):
                match = re.fullmatch(r"(\d+)-(\d+)\.part", part.name)
                if match:
                    start, end = map(int, match.groups())
                    if not 0 <= start < end <= size or part.stat().st_size != end - start:
                        raise ValueError("Invalid owned range cache")
                    spans.append((start, end, part))
            partial = destination.with_suffix(".parquet.partial")
            pointer, gaps = 0, []
            with partial.open("wb") as output:
                output.truncate(size)
                for start, end, part in sorted(spans):
                    if start > pointer:
                        gaps.append((pointer, start))
                    pointer = max(pointer, end)
                    output.seek(start)
                    with part.open("rb") as source:
                        shutil.copyfileobj(source, output)
                if pointer < size:
                    gaps.append((pointer, size))
                head = None
                for start, end in gaps:
                    if start == 0 and end == 4:
                        # Parquet's fixed magic; the full official SHA below
                        # independently confirms this reconstruction byte-for-byte.
                        output.seek(0)
                        output.write(b"PAR1")
                        continue
                    if head is None:
                        head = client.head(url)
                        head.raise_for_status()
                    for left in range(start, end, 8 * 1024 * 1024):
                        right = min(end, left + 8 * 1024 * 1024)
                        response = client.get(str(head.url), headers={"Range": f"bytes={left}-{right - 1}", "Accept-Encoding": "identity"})
                        response.raise_for_status()
                        if response.status_code != 206 or response.headers.get("Content-Range") != f"bytes {left}-{right - 1}/{size}" or len(response.content) != right - left:
                            raise ValueError("Invalid missing source range")
                        output.seek(left)
                        output.write(response.content)
                        gaps_bytes += len(response.content)
            with partial.open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != expected:
                raise ValueError(f"Source hash mismatch: {code}")
            partial.replace(destination)
        else:
            with destination.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError(f"Existing source hash mismatch: {code}")
        rows = next(pq.ParquetFile(destination).iter_batches(batch_size=10, use_threads=False)).to_pylist()
        if len(rows) != 10 or len(metadata["samples"]) != 10:
            raise ValueError("Ten source and extracted fixtures are required")
        for row, sample in zip(rows, metadata["samples"]):
            original_hash = hashlib.sha256(row["audio"]["bytes"]).hexdigest()
            saved_hash = hashlib.sha256((assets / code / sample["file"]).read_bytes()).hexdigest()
            if original_hash != saved_hash or saved_hash != sample["sha256"] or row["raw_transcription"] != sample["raw_transcription"] or row["id"] != sample["id"]:
                raise ValueError(f"Extracted fixture differs from verified source: {code}")
        metadata["complete_source_hash_verified"] = True
        atomic_write(metadata_path, json.dumps(metadata, ensure_ascii=False, indent=2))
        item = {"language": code, "source_sha256": expected, "source_bytes": size, "missing_range_bytes_downloaded": gaps_bytes,
                "verified_samples": len(rows), "status": "passed"}
        report.append(item)
        atomic_write(root / "evaluation/results/fleurs/source-verification.json", json.dumps(report, indent=2))
        print(json.dumps(item), flush=True)
