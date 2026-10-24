"""Read official JNV/JVNV ZIPs by HTTP ranges; retain explicit local assets.

JNV: Detai Xin, Shinnosuke Takamichi, Hiroshi Saruwatari; CC BY-SA 4.0.
The ZIP central directory and each selected entry's CRC are verified by zipfile.
"""
import argparse
import io
import json
from pathlib import Path
import zipfile
import httpx

parser = argparse.ArgumentParser()
parser.add_argument("--corpus", choices=["jnv", "jvnv"], default="jnv")
parser.add_argument("--proxy", default="http://127.0.0.1:7897")
parser.add_argument("--entries", nargs="*", default=[])
args = parser.parse_args()
URL = {"jnv": "https://ss-takashi.sakura.ne.jp/corpus/jnv/jnv_corpus_ver3.zip",
       "jvnv": "https://ss-takashi.sakura.ne.jp/corpus/jvnv/jvnv_ver1.zip"}[args.corpus]
target = Path(__file__).resolve().parents[1] / "evaluation/audio" / args.corpus
target.mkdir(parents=True, exist_ok=True)

class RemoteZip(io.RawIOBase):
    def __init__(self, client, size):
        self.client, self.size, self.position = client, size, 0

    def seek(self, offset, whence=0):
        self.position = offset + (self.position if whence == 1 else self.size if whence == 2 else 0)
        return self.position

    def tell(self):
        return self.position

    def seekable(self):
        return True

    def read(self, length=-1):
        end = self.size if length < 0 else min(self.size, self.position + length)
        if end <= self.position:
            return b""
        response = self.client.get(URL, headers={"Range": f"bytes={self.position}-{end - 1}", "Accept-Encoding": "identity"})
        response.raise_for_status()
        expected = f"bytes {self.position}-{end - 1}/{self.size}"
        if response.status_code != 206 or response.headers.get("Content-Range") != expected or len(response.content) != end - self.position:
            raise ValueError("Server did not return the requested ZIP range")
        self.position = end
        return response.content

with httpx.Client(proxy=args.proxy or None, trust_env=False, follow_redirects=True, timeout=60) as client:
    head = client.head(URL)
    head.raise_for_status()
    size = int(head.headers["Content-Length"])
    with zipfile.ZipFile(RemoteZip(client, size)) as archive:
        names = archive.namelist()
        (target / "index.json").write_text(json.dumps(names, ensure_ascii=False, indent=2), encoding="utf-8")
        metadata = [name for name in names if name.lower().endswith((".txt", ".csv", ".json", ".md")) and not name.startswith("__MACOSX/")]
        if args.corpus == "jvnv":
            # There are over a thousand per-utterance labels. Fetch only the
            # global metadata here; request selected labels explicitly.
            metadata = [name for name in metadata if "/nv_label/" not in name]
        print(json.dumps({"metadata_count": len(metadata), "metadata_preview": metadata[:10], "first_entries": names[:5]}, ensure_ascii=True), flush=True)
        for name in metadata + args.entries:
            relative = Path(name)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("Unsafe ZIP path")
            destination = target / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(archive.read(name))
            print("saved", name, flush=True)
    (target / "source.json").write_text(json.dumps({"url": URL, "bytes": size, "etag": head.headers.get("etag"),
        "license": "CC BY-SA 4.0", "authors": (
            "Detai Xin, Junfeng Jiang, Shinnosuke Takamichi, Yuki Saito, Akiko Aizawa, Hiroshi Saruwatari"
            if args.corpus == "jvnv" else "Detai Xin, Shinnosuke Takamichi, Hiroshi Saruwatari"),
        "homepage": f"https://sites.google.com/site/shinnosuketakamichi/research-topics/{args.corpus}_corpus",
        "corpus": args.corpus}, indent=2), encoding="utf-8")
