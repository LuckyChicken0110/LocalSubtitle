"""Extract a deterministic small FLEURS test subset through HTTP byte ranges.

Official Google FLEURS, CC BY 4.0. No complete-file hash claim for ranged reads;
pin the source revision/LFS hash and record hashes of extracted audio bytes.
"""
import hashlib
import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
import time
from pathlib import Path
import httpx
import pyarrow.parquet as pq

root = Path(__file__).resolve().parents[1]
target = root / "evaluation/audio/fleurs"
target.mkdir(parents=True, exist_ok=True)
parser = argparse.ArgumentParser()
parser.add_argument("--languages", nargs="+", choices=["zh", "ja", "en", "ko"], default=["zh", "ja", "en", "ko"])
args = parser.parse_args()

class RangeFile(io.RawIOBase):
    def __init__(self, client, url, size):
        self.client, self.size, self.position = client, size, 0
        self.cache = target / "range-cache" / hashlib.sha256(url.encode()).hexdigest()
        self.cache.mkdir(parents=True, exist_ok=True)
        # Resolve once: repeatedly asking the Hub for every small range can
        # trigger its rate limit even when the actual CDN supports ranges.
        head = client.head(url)
        head.raise_for_status()
        self.url = str(head.url)
        self.transferred = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = offset + (self.position if whence == 1 else self.size if whence == 2 else 0)
        if self.position < 0:
            raise ValueError("Negative range offset")
        return self.position

    def read(self, length=-1):
        end = self.size if length < 0 else min(self.size, self.position + length)
        if end <= self.position:
            return b""
        spans = [(start, min(end, start + 8 * 1024 * 1024)) for start in range(self.position, end, 8 * 1024 * 1024)]
        data = bytearray()
        def fetch(span):
            start, right = span
            cached = self.cache / f"{start}-{right}.part"
            if cached.exists() and cached.stat().st_size == right - start:
                content = cached.read_bytes()
                transferred = 0
            else:
                for attempt in range(4):
                    response = self.client.get(self.url, headers={"Range": f"bytes={start}-{right - 1}", "Accept-Encoding": "identity"})
                    if response.status_code not in (429, 502, 503) or attempt == 3:
                        break
                    time.sleep(min(30, 2 ** (attempt + 1)))
                response.raise_for_status()
                expected = f"bytes {start}-{right - 1}/{self.size}"
                if response.status_code != 206 or response.headers.get("Content-Range") != expected or len(response.content) != right - start:
                    raise ValueError("Incorrect Parquet range response")
                content = response.content
                cached.write_bytes(content)
                transferred = len(content)
            return content, transferred
        with ThreadPoolExecutor(max_workers=6) as pool:
            for content, transferred in pool.map(fetch, spans):
                data.extend(content)
                self.transferred += transferred
        self.position = end
        return bytes(data)

    def readinto(self, buffer):
        data = self.read(len(buffer))
        buffer[:len(data)] = data
        return len(data)

with httpx.Client(trust_env=False, follow_redirects=True, timeout=90) as client:
    response = client.get("https://hf-mirror.com/api/datasets/google/fleurs/revision/refs%2Fconvert%2Fparquet")
    response.raise_for_status()
    revision = response.json()["sha"]
    for code, config in [("zh", "cmn_hans_cn"), ("ja", "ja_jp"), ("en", "en_us"), ("ko", "ko_kr")]:
        if code not in args.languages:
            continue
        destination = target / code
        destination.mkdir(exist_ok=True)
        complete = destination / "samples.json"
        if complete.exists():
            print("already extracted", code, flush=True)
            continue
        response = client.get(f"https://hf-mirror.com/api/datasets/google/fleurs/tree/{revision}/{config}/test")
        response.raise_for_status()
        source = next(item for item in response.json() if item["path"].endswith(".parquet"))
        local = root / "evaluation/audio/fleurs-ko.parquet" if code == "ko" else None
        ranged = None
        if local and local.exists():
            parquet = pq.ParquetFile(local)
        else:
            ranged = RangeFile(client, f"https://hf-mirror.com/datasets/google/fleurs/resolve/{revision}/{source['path']}", source["size"])
            parquet = pq.ParquetFile(ranged, buffer_size=128 * 1024, pre_buffer=False)
        print(json.dumps({"language": code, "row_groups": parquet.num_row_groups,
            "first_group_rows": parquet.metadata.row_group(0).num_rows, "source_bytes": source["size"]}), flush=True)
        rows = next(parquet.iter_batches(batch_size=10, row_groups=[0], use_threads=False)).to_pylist()
        samples = []
        for index, row in enumerate(rows):
            audio = row.pop("audio")
            data = audio["bytes"]
            filename = f"{index:02d}-{row['id']}.wav"
            (destination / filename).write_bytes(data)
            # Do not carry dataset authors' absolute cache paths into our metadata.
            row.pop("path", None)
            samples.append({**row, "file": filename, "sha256": hashlib.sha256(data).hexdigest()})
        complete.write_text(json.dumps({"dataset": "google/fleurs", "license": "CC BY 4.0", "revision": revision,
            "config": config, "split": "test", "selection": "first ten rows in first test shard; no quality-based selection",
            "source_path": source["path"], "source_lfs": source.get("lfs"),
            "complete_source_hash_verified": False, "range_bytes_read": ranged.transferred if ranged else None,
            "samples": samples}, ensure_ascii=False, indent=2), encoding="utf-8")
        print("saved", code, len(samples), "audio fixtures", flush=True)
