from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import shutil
import threading
from uuid import uuid4
import httpx
from ..media import Cancelled

REPOSITORY = "Systran/faster-whisper-small"
FILES = ("config.json", "tokenizer.json", "vocabulary.txt", "model.bin")
MODEL_SHA256 = "3e305921506d8872816023e4c273e75d2419fb89b24da97b4fe7bce14170d671"
PROFILES = {
    "small": {"title": "多语言 small · 约 464 MiB", "folder": "whisper-small", "repository": REPOSITORY,
              "files": FILES, "sha256": MODEL_SHA256, "languages": ["zh", "ja", "en", "ko"]},
    "anime-int8": {"title": "日语动画 INT8 · 约 736 MiB（待质量验收）", "folder": "anime-whisper-int8",
                   "repository": "quantumcookie/anime-whisper-ct2-int8",
                   "files": ("config.json", "tokenizer.json", "vocabulary.json", "preprocessor_config.json", "model.bin"),
                   "sha256": "36c7d62510b41708edee2b850f642d2c164f5595da547552cea8e743c3abcd84", "languages": ["ja"]},
    "audio-events": {"title": "声音审核辅助 · 约 87 MiB", "folder": "audio-events", "kind": "events",
                     "repository": "Xenova/ast-finetuned-audioset-10-10-0.4593", "files": ("config.json", "onnx/model_quantized.onnx"),
                     "weight_file": "onnx/model_quantized.onnx", "sha256": "807d244b58a30eaa89f0a721fb841619c696857aabe4eac93769bd0b61497f61", "languages": []},
}


def inspect_event_model(path: Path) -> dict:
    path = Path(path)
    try:
        config = json.loads((path / "config.json").read_text(encoding="utf-8"))
        weight = path / "model_quantized.onnx"
        if not config.get("id2label") or not weight.is_file() or weight.stat().st_size < 1024:
            raise ValueError("模型不完整")
        return {"path": str(path.resolve()), "bytes": weight.stat().st_size}
    except (OSError, ValueError) as exc:
        raise ValueError("声音模型不完整；请选择含 config.json 和 model_quantized.onnx 的目录") from exc


def inspect_model(path: Path) -> dict:
    path = Path(path)
    required = ("config.json", "tokenizer.json", "model.bin")
    vocabulary = next((f for f in ("vocabulary.txt", "vocabulary.json") if (path / f).is_file()), None)
    if not path.is_dir() or not vocabulary or any(not (path / f).is_file() or (path / f).stat().st_size == 0 for f in required):
        raise ValueError("模型不完整。请选择含 config.json、tokenizer.json、vocabulary.txt 或 vocabulary.json 和 model.bin 的 CTranslate2 Whisper 模型目录")
    try:
        config = json.loads((path / "config.json").read_text(encoding="utf-8"))
        json.loads((path / "tokenizer.json").read_text(encoding="utf-8"))
    except (ValueError, UnicodeError) as exc:
        raise ValueError("模型配置无法解析") from exc
    return {"path": str(path.resolve()), "bytes": sum((path / f).stat().st_size for f in (*required, vocabulary)), "config": config}


def download_model(target: Path, *, cancel: threading.Event, endpoint="https://huggingface.co", proxy=None, progress=None, profile="small") -> Path:
    """One explicit client per download; never mutates environment or system proxy."""
    if cancel.is_set():
        raise Cancelled("下载已取消")
    spec = PROFILES[profile]
    if endpoint not in ("https://huggingface.co", "https://hf-mirror.com"):
        raise ValueError("未知模型来源")
    target = Path(target)
    if target.exists():
        raise ValueError("目标已存在，请导入已有模型或选择新目录")
    target.parent.mkdir(parents=True, exist_ok=True)
    stage = target.with_name(target.name + ".downloading-" + uuid4().hex)
    stage.mkdir()
    try:
        with httpx.Client(proxy=proxy or None, trust_env=False, follow_redirects=True, timeout=httpx.Timeout(60, connect=15)) as client:
            for name in spec["files"]:
                digest = hashlib.sha256()
                received = 0
                with client.stream("GET", f"{endpoint}/{spec['repository']}/resolve/main/{name}") as response:
                    response.raise_for_status()
                    total = int(response.headers.get("Content-Length", 0))
                    with (stage / Path(name).name).open("wb") as stream:
                        for data in response.iter_bytes(256 * 1024):
                            if cancel.is_set():
                                raise Cancelled("下载已取消")
                            stream.write(data)
                            digest.update(data)
                            received += len(data)
                            if progress:
                                progress(f"{name}: {received / 1048576:.1f}/{total / 1048576:.1f} MB")
                if name == spec.get("weight_file", "model.bin") and digest.hexdigest() != spec["sha256"]:
                    raise ValueError("模型 SHA-256 校验失败，请重试")
            if spec.get("kind") == "events":
                inspect_event_model(stage)
            else:
                inspect_model(stage)
            (stage / "source.json").write_text(json.dumps({"repository": spec["repository"], "endpoint": endpoint,
                "model_sha256": spec["sha256"], "languages": spec["languages"], "requires_alignment": profile == "anime-int8"}), encoding="utf-8")
        if cancel.is_set():
            raise Cancelled("下载已取消")
        os.replace(stage, target)
        return target
    finally:
        if stage.exists():
            shutil.rmtree(stage)
