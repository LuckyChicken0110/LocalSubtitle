"""Context-aware local subtitle translation via llama-server (GGUF) or OpenAI-compatible API.

Spawns an isolated llama-server subprocess for each GGUF model and terminates it
immediately after translation finishes so GPU VRAM is 100% reclaimed.
"""
from __future__ import annotations
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from typing import Callable, Iterator
import httpx
from .domain import Clip, Cue, LANGUAGES, Settings
from .media import Cancelled

SAKURA_SYSTEM = (
    "你是一个轻小说翻译模型，可以流畅通顺地以日本轻小说的风格将日文翻译成简体中文，"
    "并联系上下文正确使用人称代词，不擅自添加原文中没有的代词。"
)

GENERAL_SYSTEM = (
    "你是专业影视与同人字幕翻译，负责将外语字幕忠实、自然、口语化地翻译为简体中文。\n"
    "要求：\n"
    "1. 结合【前文参考】与【后文预览】保持人称、性别、称谓、语气与语境前后一致；\n"
    "2. 忠实保留原文情感、亲密/成人表达与人物发声（喘息、哭声、笑声、拟声词等，自然译为如“哈啊…”“呜呜…”），不审查、不回避、不删减；\n"
    "3. 只输出【待翻译字幕】对应的译文，严格保持相同编号格式 `[编号] 译文`，逐行一一对应，不合并、不遗漏、不添加任何解释或额外内容。"
)


def _app_root() -> Path:
    return Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parents[2]


def find_llama_server() -> Path:
    exe = "llama-server.exe" if os.name == "nt" else "llama-server"
    root = _app_root()
    candidates = [root / "resources/llama" / exe, root / "llama" / exe]
    if getattr(sys, "frozen", False):
        candidates.insert(0, Path(sys._MEIPASS) / "llama" / exe)
    for path in candidates:
        if path.is_file():
            return path
    found = shutil.which(exe)
    if found:
        return Path(found)
    raise RuntimeError(f"未找到 {exe}，请确认 resources/llama/ 目录完整，或在设置中填写 OpenAI 兼容 API 地址")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def is_sakura_model(model_name_or_path: str) -> bool:
    return "sakura" in Path(model_name_or_path).name.lower()


def _clean_line(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\r\n", "\n").replace("\r", "\n")).strip()


def _parse_numbered(reply: str, expected: int) -> list[str] | None:
    """Parse `[1] ... [N] ...` lines strictly; return None if count doesn't match."""
    cleaned = re.sub(r"<think>.*?</think>", "", reply, flags=re.S).strip()
    lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
    numbered: dict[int, str] = {}
    for line in lines:
        m = re.match(r"^\[?(\d+)\]?[\.\)\]:：、\s]+(.*)$", line)
        if m:
            idx = int(m.group(1))
            if 1 <= idx <= expected and idx not in numbered:
                numbered[idx] = m.group(2).strip()
    if len(numbered) == expected:
        return [numbered[i] for i in range(1, expected + 1)]
    if len(lines) == expected:
        return [re.sub(r"^\[?\d+\]?[\.\)\]:：、\s]*", "", line).strip() for line in lines]
    return None


def _parse_sakura_lines(reply: str, expected: int) -> list[str] | None:
    cleaned = re.sub(r"<think>.*?</think>", "", reply, flags=re.S).strip()
    lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
    if len(lines) == expected:
        return lines
    return None


class LlamaServerSession:
    """Ephemeral llama-server child process with strict VRAM cleanup on exit."""

    def __init__(self, model_path: Path, *, device: str = "cuda", ctx_size: int = 4096, cancel: threading.Event | None = None):
        self.model_path = Path(model_path)
        self.device = device
        self.ctx_size = ctx_size
        self.cancel = cancel or threading.Event()
        self.port = _free_port()
        self.base_url = f"http://127.0.0.1:{self.port}/v1"
        self._proc: subprocess.Popen | None = None
        self._log_file = None

    def __enter__(self) -> "LlamaServerSession":
        if not self.model_path.is_file():
            raise ValueError(f"翻译模型文件不存在：{self.model_path}")
        server = find_llama_server()
        env = dict(os.environ)
        root = _app_root()
        extra_bins = [
            server.parent,
            root / "resources/cuda/nvidia/cublas/bin",
            root / "resources/cuda/nvidia/cuda_runtime/bin",
            root / "resources/cuda/nvidia/cudnn/bin",
        ]
        existing = [str(p.resolve()) for p in extra_bins if p.is_dir()]
        if existing:
            env["PATH"] = os.pathsep.join(existing) + os.pathsep + env.get("PATH", "")
        ngl = "99" if self.device == "cuda" else "0"
        args = [
            str(server),
            "-m", str(self.model_path),
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "-c", str(self.ctx_size),
            "-ngl", ngl,
            "-np", "1",
            "--no-webui",
        ]
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        self._log_file = tempfile.TemporaryFile()
        self._proc = subprocess.Popen(args, stdout=self._log_file, stderr=self._log_file, env=env, creationflags=flags)
        try:
            deadline = time.monotonic() + 120.0
            with httpx.Client(trust_env=False, timeout=2.0) as client:
                while time.monotonic() < deadline:
                    if self.cancel.is_set():
                        raise Cancelled("翻译已取消")
                    if self._proc.poll() is not None:
                        rc = self._proc.returncode
                        self._log_file.seek(0)
                        detail = self._log_file.read().decode("utf-8", errors="replace")[-1500:]
                        raise RuntimeError(f"本地翻译引擎启动失败（退出码 {rc}）：\n{detail}")
                    try:
                        resp = client.get(f"http://127.0.0.1:{self.port}/health")
                        if resp.status_code == 200:
                            return self
                    except httpx.HTTPError:
                        pass
                    time.sleep(0.25)
            raise RuntimeError("本地翻译引擎启动超时")
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait()
        self._proc = None
        if self._log_file is not None:
            try:
                self._log_file.close()
            except OSError:
                pass
            self._log_file = None


def _chat_completion(client: httpx.Client, base_url: str, api_key: str, model: str,
                     messages: list[dict], *, temperature: float = 0.2,
                     max_tokens: int = 1024, freq_penalty: float = 0.05) -> str:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "top_p": 0.9,
        "max_tokens": max_tokens,
        "frequency_penalty": freq_penalty,
    }
    response = client.post(url, headers=headers, json=payload)
    response.raise_for_status()
    data = response.json()
    return str(data["choices"][0]["message"]["content"]).strip()


def _build_general_messages(batch: list[str], source_lang: str,
                            prev_pairs: list[tuple[str, str]], next_lines: list[str]) -> list[dict]:
    lang_name = LANGUAGES.get(source_lang, source_lang)
    sections = []
    if prev_pairs:
        ctx = "\n".join(f"原文：{o} -> 译文：{t}" for o, t in prev_pairs)
        sections.append(f"【前文参考（仅作上下文，不要重复输出）】\n{ctx}")
    target = "\n".join(f"[{i}] {line}" for i, line in enumerate(batch, 1))
    sections.append(f"【待翻译字幕（源语言：{lang_name}，共 {len(batch)} 条，严格按 [1]~[{len(batch)}] 逐行输出简体中文）】\n{target}")
    if next_lines:
        sections.append("【后文预览（仅作语境参考，不要翻译输出）】\n" + "\n".join(next_lines))
    return [
        {"role": "system", "content": GENERAL_SYSTEM},
        {"role": "user", "content": "\n\n".join(sections)},
    ]


def _build_sakura_messages(batch: list[str], prev_pairs: list[tuple[str, str]]) -> list[dict]:
    messages = [{"role": "system", "content": SAKURA_SYSTEM}]
    if prev_pairs:
        messages.append({"role": "user", "content": "将下面的日文文本翻译成中文：\n" + "\n".join(o for o, _ in prev_pairs)})
        messages.append({"role": "assistant", "content": "\n".join(t for _, t in prev_pairs)})
    messages.append({"role": "user", "content": "将下面的日文文本翻译成中文：\n" + "\n".join(batch)})
    return messages


def _translate_slice(client: httpx.Client, base_url: str, api_key: str, model: str,
                     batch: list[str], source_lang: str, prev_pairs: list[tuple[str, str]],
                     next_lines: list[str], sakura: bool, cancel: threading.Event) -> list[str]:
    if cancel.is_set():
        raise Cancelled("翻译已取消")
    messages = _build_sakura_messages(batch, prev_pairs) if sakura else _build_general_messages(batch, source_lang, prev_pairs, next_lines)
    reply = _chat_completion(client, base_url, api_key, model, messages,
                             temperature=0.1 if sakura else 0.2,
                             max_tokens=max(256, len(batch) * 96))
    parsed = _parse_sakura_lines(reply, len(batch)) if sakura else _parse_numbered(reply, len(batch))
    if parsed is not None:
        return parsed
    # Mismatched line count: bisect recursively down to single line to guarantee 1:1 alignment.
    if len(batch) > 1:
        mid = len(batch) // 2
        left = _translate_slice(client, base_url, api_key, model, batch[:mid], source_lang,
                                prev_pairs, batch[mid:] + next_lines[:2], sakura, cancel)
        updated_prev = (prev_pairs + list(zip(batch[:mid], left)))[-6:]
        right = _translate_slice(client, base_url, api_key, model, batch[mid:], source_lang,
                                 updated_prev, next_lines, sakura, cancel)
        return left + right
    # Single-line fallback: strip any stray numbering/quotes and take first non-empty line.
    cleaned = re.sub(r"<think>.*?</think>", "", reply, flags=re.S).strip()
    first = next((ln.strip() for ln in cleaned.splitlines() if ln.strip()), cleaned)
    return [re.sub(r"^\[?1\]?[\.\)\]:：、\s]*", "", first).strip()]


def resolve_translator_target(settings: Settings, language: str) -> tuple[str, str, str, bool]:
    """Return (mode: 'api'|'gguf', target_url_or_path, model_name, is_sakura)."""
    if settings.translator_api_url.strip():
        model = settings.translator_api_model.strip() or "local-model"
        return "api", settings.translator_api_url.strip(), model, is_sakura_model(model)
    ja_path = settings.translator_ja_path.strip()
    gen_path = settings.translator_general_path.strip()
    chosen = ja_path if (language == "ja" and ja_path) else (gen_path or ja_path)
    if not chosen:
        raise ValueError("请先在“模型与资源”中配置翻译 GGUF 模型，或填写 OpenAI 兼容 API 地址")
    return "gguf", chosen, Path(chosen).stem, is_sakura_model(chosen)


def translate_cues(
    clips: list[Clip],
    cues: list[Cue],
    settings: Settings,
    cancel: threading.Event,
    progress: Callable[[str], None] | None = None,
    batch_size: int = 8,
    context_prev: int = 6,
    context_next: int = 3,
) -> Iterator[list[tuple[str, str]]]:
    """Yield [(cue_id, translation), ...] batches using sliding-window context.

    Groups work by selected backend/GGUF so at most ONE local GGUF model is loaded
    into GPU VRAM at a time and freed immediately after its group completes.
    """
    clip_lang = {c.id: c.language for c in clips}
    ordered = sorted(cues, key=lambda c: (c.start_ms, c.end_ms))
    # Skip excluded, empty, or already-Chinese cues unless explicitly needed.
    eligible: list[tuple[Cue, str, tuple[str, str, str, bool]]] = []
    for cue in ordered:
        text = _clean_line(cue.text)
        if cue.excluded or not text:
            continue
        lang = clip_lang.get(cue.clip_id, "en")
        if lang == "zh":
            continue
        route = resolve_translator_target(settings, lang)
        eligible.append((cue, lang, route))
    if not eligible:
        raise ValueError("没有需要翻译的非中文有效字幕（已排除或空字幕会被跳过）")

    # Group indices by route so each GGUF model loads once and releases VRAM before the next.
    routes_order: list[tuple[str, str, str, bool]] = []
    grouped: dict[tuple[str, str, str, bool], list[int]] = {}
    for pos, (_, _, route) in enumerate(eligible):
        if route not in grouped:
            routes_order.append(route)
            grouped[route] = []
        grouped[route].append(pos)

    all_texts = [_clean_line(cue.text) for cue, _, _ in eligible]
    translated_map: dict[int, str] = {}
    total_done = 0
    total_count = len(eligible)

    for route in routes_order:
        mode, target, model_name, sakura = route
        indices = grouped[route]
        if cancel.is_set():
            raise Cancelled("翻译已取消")

        def run_with_endpoint(base_url: str, api_key: str, *, trust_env: bool = False) -> Iterator[list[tuple[str, str]]]:
            nonlocal total_done
            with httpx.Client(trust_env=trust_env, timeout=httpx.Timeout(180, connect=15)) as client:
                # Split into contiguous runs by language to preserve clean context windows.
                cursor = 0
                while cursor < len(indices):
                    chunk_idxs = indices[cursor:cursor + batch_size]
                    src_lang = eligible[chunk_idxs[0]][1]
                    # Keep one contiguous same-language run per batch
                    same_lang: list[int] = []
                    for idx in chunk_idxs:
                        if eligible[idx][1] == src_lang and (not same_lang or idx == same_lang[-1] + 1):
                            same_lang.append(idx)
                        else:
                            break
                    chunk_idxs = same_lang
                    first_pos, last_pos = chunk_idxs[0], chunk_idxs[-1]
                    prev_pairs = [
                        (all_texts[p], translated_map[p])
                        for p in range(max(0, first_pos - context_prev), first_pos)
                        if p in translated_map
                    ]
                    next_lines = [all_texts[p] for p in range(last_pos + 1, min(total_count, last_pos + 1 + context_next))]
                    batch_texts = [all_texts[p] for p in chunk_idxs]
                    if progress:
                        progress(f"上下文翻译中 ({total_done}/{total_count}) · {model_name} · {LANGUAGES.get(src_lang, src_lang)}")
                    out_texts = _translate_slice(client, base_url, api_key, model_name, batch_texts,
                                                 src_lang, prev_pairs, next_lines, sakura, cancel)
                    updates = []
                    for p, tr in zip(chunk_idxs, out_texts):
                        translated_map[p] = tr
                        updates.append((eligible[p][0].id, tr))
                    total_done += len(chunk_idxs)
                    cursor += len(chunk_idxs)
                    yield updates

        if mode == "api":
            is_local = any(h in target.lower() for h in ("127.0.0.1", "localhost", "[::1]"))
            yield from run_with_endpoint(target, settings.translator_api_key.strip(), trust_env=not is_local)
        else:
            if progress:
                progress(f"正在加载本地翻译模型 {model_name}（{settings.device}）…")
            with LlamaServerSession(Path(target), device=settings.device, cancel=cancel) as session:
                yield from run_with_endpoint(session.base_url, "", trust_env=False)
