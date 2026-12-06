from __future__ import annotations
import json
from pathlib import Path
import threading
import pytest
from local_subtitle.domain import AudioTrack, Clip, Cue, MediaInfo, Project, Settings
from local_subtitle.storage import load_project, save_project
from local_subtitle.timeline import render_srt
from local_subtitle import translation as tr


def test_parse_numbered_and_sakura_lines():
    assert tr._parse_numbered("[1] 你好\n[2] 晚安", 2) == ["你好", "晚安"]
    assert tr._parse_numbered("<think>内部思考</think>\n1. 第一行\n2、第二行", 2) == ["第一行", "第二行"]
    assert tr._parse_numbered("只有两行\n不带编号", 2) == ["只有两行", "不带编号"]
    assert tr._parse_numbered("[1] 合并成了一行", 2) is None

    assert tr._parse_sakura_lines("你好\n晚安", 2) == ["你好", "晚安"]
    assert tr._parse_sakura_lines("<think>x</think>\n你好\n晚安", 2) == ["你好", "晚安"]
    assert tr._parse_sakura_lines("只返回一行", 2) is None


def test_resolve_translator_target_routes_by_language_and_api():
    s = Settings(
        translator_ja_path="C:/models/sakura-7b-qwen2.5-v1.0-iq4xs.gguf",
        translator_general_path="C:/models/Qwen2.5-7B-Instruct-abliterated.Q4_K_M.gguf",
    )
    assert tr.resolve_translator_target(s, "ja") == (
        "gguf",
        "C:/models/sakura-7b-qwen2.5-v1.0-iq4xs.gguf",
        "sakura-7b-qwen2.5-v1.0-iq4xs",
        True,
    )
    assert tr.resolve_translator_target(s, "en") == (
        "gguf",
        "C:/models/Qwen2.5-7B-Instruct-abliterated.Q4_K_M.gguf",
        "Qwen2.5-7B-Instruct-abliterated.Q4_K_M",
        False,
    )
    assert tr.resolve_translator_target(s, "ko")[3] is False

    # Fallback when only general model is configured
    s_gen_only = Settings(translator_general_path="C:/models/general.gguf")
    assert tr.resolve_translator_target(s_gen_only, "ja")[1] == "C:/models/general.gguf"

    # API mode takes precedence over local GGUFs
    s_api = Settings(
        translator_ja_path="C:/models/sakura.gguf",
        translator_api_url="http://127.0.0.1:8080/v1",
        translator_api_model="sakura-14b",
    )
    assert tr.resolve_translator_target(s_api, "en") == ("api", "http://127.0.0.1:8080/v1", "sakura-14b", True)

    with pytest.raises(ValueError, match="配置翻译"):
        tr.resolve_translator_target(Settings(), "ja")


def test_translate_slice_bisects_on_line_count_mismatch(monkeypatch):
    calls: list[list[dict]] = []

    def fake_chat(client, base_url, api_key, model, messages, **kwargs):
        calls.append(messages)
        user_msg = messages[-1]["content"]
        # First call has 4 lines -> simulate malformed merged output (2 lines)
        if "[4]" in user_msg:
            return "[1] 合并了前两行\n[2] 合并了后两行"
        # Bisected 2-line calls succeed cleanly
        if "[1] A" in user_msg:
            return "[1] 译A\n[2] 译B"
        if "[1] C" in user_msg:
            assert "原文：A -> 译文：译A" in user_msg
            assert "原文：B -> 译文：译B" in user_msg
            return "[1] 译C\n[2] 译D"
        raise AssertionError(f"Unexpected prompt: {user_msg}")

    monkeypatch.setattr(tr, "_chat_completion", fake_chat)
    out = tr._translate_slice(
        client=None,  # type: ignore[arg-type]
        base_url="http://127.0.0.1:1/v1",
        api_key="",
        model="general",
        batch=["A", "B", "C", "D"],
        source_lang="en",
        prev_pairs=[],
        next_lines=["E"],
        sakura=False,
        cancel=threading.Event(),
    )
    assert out == ["译A", "译B", "译C", "译D"]
    assert len(calls) == 3


def test_translate_cues_serializes_gpu_sessions_and_passes_sliding_context(monkeypatch, tmp_path):
    ja_gguf = tmp_path / "sakura-7b.gguf"
    en_gguf = tmp_path / "qwen-abliterated.gguf"
    ja_gguf.write_bytes(b"gguf")
    en_gguf.write_bytes(b"gguf")

    active_sessions = [0]
    max_concurrent = [0]
    loaded_models: list[str] = []

    class FakeSession:
        def __init__(self, model_path: Path, *, device: str = "cuda", ctx_size: int = 4096, cancel=None):
            self.model_path = Path(model_path)
            self.base_url = f"http://fake-{self.model_path.stem}/v1"

        def __enter__(self):
            active_sessions[0] += 1
            max_concurrent[0] = max(max_concurrent[0], active_sessions[0])
            loaded_models.append(self.model_path.name)
            return self

        def __exit__(self, *args):
            active_sessions[0] -= 1

    monkeypatch.setattr(tr, "LlamaServerSession", FakeSession)

    captured_prompts: list[tuple[str, list[dict]]] = []

    def fake_chat(client, base_url, api_key, model, messages, **kwargs):
        captured_prompts.append((model, messages))
        if "sakura" in model:
            src_lines = messages[-1]["content"].splitlines()[1:]
            return "\n".join(f"日译:{line}" for line in src_lines)
        # General numbered mode
        user_msg = messages[-1]["content"]
        lines = [ln for ln in user_msg.splitlines() if ln.startswith("[") and "] " in ln]
        return "\n".join(f"[{i}] 英译:{ln.split('] ', 1)[1]}" for i, ln in enumerate(lines, 1))

    monkeypatch.setattr(tr, "_chat_completion", fake_chat)

    clips = [
        Clip("c_ja1", 0, 10000, "ja", 1),
        Clip("c_en", 10000, 20000, "en", 1),
        Clip("c_zh", 20000, 25000, "zh", 1),
        Clip("c_ja2", 25000, 30000, "ja", 1),
    ]
    cues = [
        Cue("j1", "c_ja1", 1000, 2000, "おはよう"),
        Cue("j2", "c_ja1", 2000, 3000, "元気？"),
        Cue("j3", "c_ja1", 3000, 4000, "行こう"),
        Cue("j_ex", "c_ja1", 4000, 5000, "ノイズ", excluded=True),
        Cue("e1", "c_en", 11000, 12000, "Don't stop"),
        Cue("e2", "c_en", 12000, 13000, "Come closer"),
        Cue("z1", "c_zh", 21000, 22000, "已经是中文"),
        Cue("j4", "c_ja2", 26000, 27000, "またね"),
    ]
    settings = Settings(
        device="cuda",
        translator_ja_path=str(ja_gguf),
        translator_general_path=str(en_gguf),
    )

    batches = list(tr.translate_cues(clips, cues, settings, threading.Event(), batch_size=2, context_prev=2, context_next=1))
    flat = dict(pair for batch in batches for pair in batch)

    assert set(flat.keys()) == {"j1", "j2", "j3", "e1", "e2", "j4"}
    assert "j_ex" not in flat and "z1" not in flat
    assert flat["j1"] == "日译:おはよう"
    assert flat["j4"] == "日译:またね"
    assert flat["e1"] == "英译:Don't stop"
    # Strictly ONE GPU session at a time, and each model loaded only once!
    assert max_concurrent[0] == 1
    assert active_sessions[0] == 0
    assert loaded_models == ["sakura-7b.gguf", "qwen-abliterated.gguf"]
    # Batch 2 of ja1 (j3) must receive prior ja1 history (j1, j2) as assistant turn
    assert any(m[1]["role"] == "user" and "おはよう" in m[1]["content"] and m[2]["role"] == "assistant" for model, m in captured_prompts if "sakura" in model and len(m) >= 4)
    # Non-contiguous j3 and j4 must NOT be merged into a single batch
    ja_batch_sizes = [len(m[-1]["content"].splitlines()) - 1 for model, m in captured_prompts if "sakura" in model]
    assert ja_batch_sizes == [2, 1, 1]


def test_render_srt_modes_and_project_translation_roundtrip(tmp_path):
    cues = [
        Cue("1", "c1", 0, 1500, "Hello", translation="你好"),
        Cue("2", "c1", 2000, 3500, "Haah...", translation=""),
        Cue("3", "c1", 4000, 5000, "同文", translation="同文"),
        Cue("4", "c1", 5000, 6000, "skip", excluded=True, translation="跳过"),
    ]
    orig = render_srt(cues, mode="original")
    assert "Hello" in orig and "你好" not in orig and "skip" not in orig

    trans = render_srt(cues, mode="translation")
    assert "你好" in trans and "Hello" not in trans
    assert "Haah..." in trans  # Falls back to original when translation empty

    bi = render_srt(cues, mode="bilingual")
    assert "你好\nHello" in bi
    assert "同文\n同文" not in bi and "同文" in bi

    proj = Project(
        source_path=str(tmp_path / "video.mp4"),
        duration_ms=10000,
        clips=[Clip("c1", 0, 10000, "en", 1)],
        cues=cues,
        settings=Settings(translator_ja_path="a.gguf", translator_general_path="b.gguf", translator_api_model="m1"),
    )
    pfile = tmp_path / "demo.localsub.json"
    save_project(proj, pfile)
    loaded = load_project(pfile)
    assert loaded.cues[0].translation == "你好"
    assert loaded.settings.translator_ja_path == "a.gguf"
    assert loaded.settings.translator_general_path == "b.gguf"

    # Legacy v1 JSON without `translation` field still loads cleanly
    raw = json.loads(pfile.read_text(encoding="utf-8"))
    for c in raw["cues"]:
        c.pop("translation", None)
    pfile.write_text(json.dumps(raw), encoding="utf-8")
    legacy = load_project(pfile)
    assert all(c.translation == "" for c in legacy.cues)


def test_ui_translation_column_and_bilingual_overlay(qtbot, tmp_path):
    from local_subtitle.ui.main_window import MainWindow
    source = tmp_path / "demo.mp4"
    source.write_bytes(b"fixture")
    window = MainWindow(data_root=tmp_path / "data")
    qtbot.addWidget(window)
    window.set_media(MediaInfo(source, 10000, audio_tracks=[AudioTrack(1)]), preview=False)
    clip = window.project.clips[0]
    window.project.cues = [Cue("c1", clip.id, 1000, 3000, "Hello there", translation="你好呀")]
    window.refresh_cues()

    # Column 3 is editable translation
    window.cue_table.item(0, 3).setText("嗨，你好")
    assert window.project.cues[0].translation == "嗨，你好"

    # Overlay switches cleanly between bilingual, original, and translation
    window.overlay_mode.setCurrentIndex(window.overlay_mode.findData("bilingual"))
    window._update_overlay_subtitle(1500)
    assert window.player.video.subtitle_text == "嗨，你好\nHello there"

    window.overlay_mode.setCurrentIndex(window.overlay_mode.findData("original"))
    window._update_overlay_subtitle(1500)
    assert window.player.video.subtitle_text == "Hello there"

    window.overlay_mode.setCurrentIndex(window.overlay_mode.findData("translation"))
    window._update_overlay_subtitle(1500)
    assert window.player.video.subtitle_text == "嗨，你好"


def test_llama_session_cleans_up_process_if_enter_fails(monkeypatch, tmp_path):
    model = tmp_path / "dummy.gguf"
    model.write_bytes(b"gguf")
    terminated = [False]

    class FakeProc:
        returncode = None
        def poll(self):
            return None if not terminated[0] else 0
        def terminate(self):
            terminated[0] = True
        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(tr, "find_llama_server", lambda: tmp_path / "llama-server.exe")
    monkeypatch.setattr(tr.subprocess, "Popen", lambda *a, **kw: FakeProc())
    def boom(*a, **kw):
        raise FileNotFoundError(2, "No such file or directory")
    monkeypatch.setattr(tr.httpx, "Client", boom)

    with pytest.raises(FileNotFoundError):
        with tr.LlamaServerSession(model, device="cuda"):
            pass
    assert terminated[0] is True

