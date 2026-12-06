from pathlib import Path
import threading
import pytest
from local_subtitle.domain import MediaInfo, AudioTrack, Cue


def test_native_window_manual_language_clips_and_subtitle_edit(qtbot, tmp_path):
    from local_subtitle.ui.main_window import MainWindow
    source = tmp_path / "test.mp4"
    source.write_bytes(b"fixture")
    window = MainWindow(data_root=tmp_path / "data")
    qtbot.addWidget(window)
    window.set_media(MediaInfo(source, 20000, audio_tracks=[AudioTrack(1)]), preview=False)
    window.in_time.setText("00:00:00.000")
    window.out_time.setText("00:00:10.000")
    window.language.setCurrentIndex(window.language.findData("ja"))
    window.add_clip()
    window.in_time.setText("00:00:10.000")
    window.out_time.setText("00:00:20.000")
    window.language.setCurrentIndex(window.language.findData("en"))
    window.add_clip()
    assert [c.language for c in window.project.clips] == ["ja", "en"]
    assert window.project.clips[1].start_ms == 10000
    clip = window.project.clips[0]
    window.project.cues = [Cue("a", clip.id, 1000, 2000, "はぁ")]
    window.refresh_cues()
    window.cue_table.item(0, 2).setText("はぁー")
    assert window.project.cues[0].text == "はぁー"
    assert window.device.currentData() == "cpu"
    assert window.model_path.text() == "" or Path(window.model_path.text()).exists()


def test_refresh_existing_selection_updates_language_controls(qtbot, tmp_path):
    from local_subtitle.ui.main_window import MainWindow
    source = tmp_path / "test.mp4"
    source.write_bytes(b"fixture")
    window = MainWindow(data_root=tmp_path / "data")
    qtbot.addWidget(window)
    window.set_media(MediaInfo(source, 10000, audio_tracks=[AudioTrack(1)]), preview=False)
    window.project.clips[0].language = "ko"
    window.refresh_clips()
    assert window.language.currentData() == "ko"


@pytest.mark.parametrize("accept", [True, False])
def test_retry_selected_cue_uses_own_range_language_and_preserves_original(qtbot, tmp_path, monkeypatch, accept):
    from local_subtitle.ui import main_window as module
    from PySide6.QtWidgets import QMessageBox
    source = tmp_path / "source.mp4"
    source.write_bytes(b"fixture")
    window = module.MainWindow(data_root=tmp_path / "data")
    qtbot.addWidget(window)
    window.set_media(MediaInfo(source, 20000, audio_tracks=[AudioTrack(1)]), preview=False)
    clip = window.project.clips[0]
    clip.language = "ja"
    selected = Cue("target", clip.id, 5000, 7000, "…", ["仅有标点或符号，未识别出文字"], True)
    other = Cue("other", clip.id, 9000, 10000, "手工保留")
    window.project.cues = [selected, other]
    window.refresh_cues()
    window.cue_table.selectRow(0)
    window.model_path.setText(str(tmp_path / "baseline"))
    window.japanese_model_path.setText(str(tmp_path / "specialist"))
    window.language.setCurrentIndex(window.language.findData("en"))
    monkeypatch.setattr(module, "inspect_model", lambda path: None)
    requests, questions = [], []
    def recognize(media, retry_clip, settings, cache, cancel):
        requests.append((retry_clip, settings))
        return [Cue("candidate", retry_clip.id, 5200, 6600, "はぁ")]
    monkeypatch.setattr(module, "recognize_clip", recognize)
    def question(*args):
        questions.append(args[2])
        assert selected.text == "…"  # No change before explicit adoption.
        return QMessageBox.Yes if accept else QMessageBox.No
    monkeypatch.setattr(QMessageBox, "question", question)
    window.retry_selected_cue()
    qtbot.waitUntil(lambda: not window._busy, timeout=3000)
    assert len(requests) == 1
    assert (requests[0][0].start_ms, requests[0][0].end_ms, requests[0][0].language) == (5000, 7000, "ja")
    assert requests[0][1].japanese_model_path == ""
    assert questions and "はぁ" in questions[0]
    assert selected.text == ("はぁ" if accept else "…")
    assert selected.excluded and (selected.start_ms, selected.end_ms) == (5000, 7000)
    assert other.text == "手工保留"
    assert window.dirty is accept
    assert ("已采用" if accept else "原结果已保留") in window.statusBar().currentMessage()
    if accept:
        assert any("原结果：…" in reason for reason in selected.review_reasons)
        from local_subtitle.storage import save_project, load_project
        path = tmp_path / "retry.lsub"
        save_project(window.project, path)
        restored = load_project(path).cues[0]
        assert restored.text == "はぁ" and restored.excluded
        assert any("原结果：…" in reason for reason in restored.review_reasons)
        window.cue_table.selectRow(0)
        window.approve_cues()
        save_project(window.project, path)
        window.project = load_project(path)
        window.refresh_cues()
        assert "原结果：…" in window.cue_table.item(0, 2).toolTip()
        # An excluded row stays excluded; approving doesn't re-enable export.
        assert window.cue_table.item(0, 4).text() == "已排除"


def test_cue_retry_keeps_separate_english_words_readable(qtbot, tmp_path, monkeypatch):
    from local_subtitle.ui import main_window as module
    from PySide6.QtWidgets import QMessageBox
    source = tmp_path / "source.mp4"
    source.write_bytes(b"fixture")
    window = module.MainWindow(data_root=tmp_path / "data")
    qtbot.addWidget(window)
    window.set_media(MediaInfo(source, 5000, audio_tracks=[AudioTrack(1)]), preview=False)
    window.project.clips[0].language = "en"
    cue = Cue("user", window.project.clips[0].id, 1000, 3000, "…")
    window.project.cues = [cue]
    window.refresh_cues()
    window.cue_table.selectRow(0)
    monkeypatch.setattr(module, "inspect_model", lambda path: None)
    monkeypatch.setattr(module, "recognize_clip", lambda media, clip, *args: [
        Cue("one", clip.id, 1000, 2000, "hello"), Cue("two", clip.id, 2000, 3000, "world")])
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.Yes)
    window.retry_selected_cue()
    qtbot.waitUntil(lambda: not window._busy, timeout=3000)
    assert cue.text == "hello\nworld"


@pytest.mark.parametrize("outcome", ["error", "cancel", "empty", "punctuation"])
def test_cue_retry_failure_or_no_words_keeps_user_result(qtbot, tmp_path, monkeypatch, outcome):
    from local_subtitle.ui import main_window as module
    from local_subtitle.media import Cancelled
    from PySide6.QtWidgets import QMessageBox
    source = tmp_path / "source.mp4"
    source.write_bytes(b"fixture")
    window = module.MainWindow(data_root=tmp_path / "data")
    qtbot.addWidget(window)
    window.set_media(MediaInfo(source, 5000, audio_tracks=[AudioTrack(1)]), preview=False)
    cue = Cue("user", window.project.clips[0].id, 1000, 2000, "手工原文", ["旧审核"])
    window.project.cues = [cue]
    window.refresh_cues()
    window.cue_table.selectRow(0)
    monkeypatch.setattr(module, "inspect_model", lambda path: None)
    errors, questions = [], []
    monkeypatch.setattr(window, "show_error", errors.append)
    monkeypatch.setattr(QMessageBox, "question", lambda *args: questions.append(args) or QMessageBox.Yes)
    def recognize(media, retry_clip, settings, cache, cancel):
        if outcome == "error":
            raise RuntimeError("recognition failed")
        if outcome == "cancel":
            raise Cancelled("任务已取消")
        return [] if outcome == "empty" else [Cue("p", retry_clip.id, 1000, 2000, "…")]
    monkeypatch.setattr(module, "recognize_clip", recognize)
    window.retry_selected_cue()
    qtbot.waitUntil(lambda: not window._busy, timeout=3000)
    assert cue.text == "手工原文" and cue.review_reasons == ["旧审核"]
    assert not window.dirty and not questions
    assert bool(errors) == (outcome in ("error", "cancel"))


def test_worker_reports_error_and_can_cancel(qtbot):
    from local_subtitle.ui.workers import Task
    from local_subtitle.media import Cancelled
    def operation(cancel, progress):
        progress("working")
        cancel.wait(5)
        if cancel.is_set():
            raise Cancelled("任务已取消")
    task = Task(operation)
    with qtbot.waitSignal(task.failed, timeout=3000) as result:
        task.start()
        task.cancel.set()
    assert "取消" in result.args[0]
    task.wait(3000)


@pytest.mark.skipif(not (Path(__file__).parents[1] / "test.mp4").exists(), reason="user sample not present")
def test_video_preview_exposes_decoded_frame(qtbot):
    from local_subtitle.ui.player import Player
    player = Player()
    qtbot.addWidget(player)
    player.audio.setVolume(0)
    player.load(Path(__file__).parents[1] / "test.mp4")
    player.player.play()
    qtbot.waitUntil(lambda: getattr(player.video, "frame_image", None) is not None, timeout=5000)
    assert not player.video.frame_image.isNull()
    player.player.stop()


def test_video_without_audio_still_has_editable_clip(qtbot, tmp_path):
    from local_subtitle.ui.main_window import MainWindow
    source = tmp_path / "silent.mp4"
    source.write_bytes(b"fixture")
    window = MainWindow(data_root=tmp_path / "data")
    qtbot.addWidget(window)
    window.set_media(MediaInfo(source, 10000, audio_tracks=[]), preview=False)
    assert len(window.project.clips) == 1
    assert window.project.clips[0].audio_stream_index == -1
    window.out_time.setText("00:00:08.000")
    window.update_clip()
    assert window.project.clips[0].end_ms == 8000
    with pytest.raises(ValueError, match="没有音轨"):
        window.start_recognition()


def test_opening_one_track_media_resets_player_audio_selection(qtbot, tmp_path):
    from local_subtitle.ui.main_window import MainWindow
    source = tmp_path / "fixture.mp4"
    source.write_bytes(b"fixture")
    window = MainWindow(data_root=tmp_path / "data")
    qtbot.addWidget(window)
    window.set_media(MediaInfo(source, 10000, audio_tracks=[AudioTrack(1), AudioTrack(2)]), preview=False)
    window.audio_track.setCurrentIndex(1)
    assert window.player.track_ordinal == 1
    window.set_media(MediaInfo(source, 10000, audio_tracks=[AudioTrack(1)]), preview=False)
    assert window.audio_track.currentIndex() == 0
    assert window.player.track_ordinal == 0


def test_cue_and_clip_replay_use_their_own_audio_track(qtbot, tmp_path):
    from local_subtitle.ui.main_window import MainWindow
    from local_subtitle.domain import Clip
    source = tmp_path / "fixture.mp4"
    source.write_bytes(b"fixture")
    window = MainWindow(data_root=tmp_path / "data")
    qtbot.addWidget(window)
    window.set_media(MediaInfo(source, 10000, audio_tracks=[AudioTrack(1), AudioTrack(2)]), preview=False)
    window.project.clips = [Clip("a", 0, 5000, "ja", 1), Clip("b", 5000, 10000, "en", 2)]
    window.project.cues = [Cue("x", "b", 6000, 7000, "hello")]
    window.refresh_clips()
    window.preview_cue(0)
    assert window.player.track_ordinal == window.audio_track.currentIndex() == 1
    window.clip_table.selectRow(0)
    window.preview_clip()
    assert window.player.track_ordinal == window.audio_track.currentIndex() == 0


@pytest.mark.parametrize("legacy", [False, True])
def test_adding_second_clip_preserves_edited_default(qtbot, tmp_path, legacy):
    from local_subtitle.ui.main_window import MainWindow
    source = tmp_path / "fixture.mp4"
    source.write_bytes(b"fixture")
    window = MainWindow(data_root=tmp_path / "data")
    qtbot.addWidget(window)
    window.set_media(MediaInfo(source, 10000, audio_tracks=[AudioTrack(1)]), preview=False)
    if legacy:
        window.project.clips[0].end_ms = 5000
    else:
        window.out_time.setText("00:00:05.000")
        window.update_clip()
    window.in_time.setText("00:00:05.000")
    window.out_time.setText("00:00:10.000")
    window.add_clip()
    assert [(c.start_ms, c.end_ms) for c in window.project.clips] == [(0, 5000), (5000, 10000)]


def test_normalized_export_name_requires_confirmation(qtbot, tmp_path, monkeypatch):
    from local_subtitle.ui.main_window import MainWindow
    from PySide6.QtWidgets import QFileDialog, QMessageBox
    source = tmp_path / "fixture.mp4"
    source.write_bytes(b"fixture")
    existing = tmp_path / "output.mp4"
    existing.write_bytes(b"keep")
    window = MainWindow(data_root=tmp_path / "data")
    qtbot.addWidget(window)
    window.set_media(MediaInfo(source, 10000, audio_tracks=[AudioTrack(1)]), preview=False)
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(tmp_path / "output.txt"), ""))
    questions = []
    def decline(*args):
        questions.append(args)
        return QMessageBox.No
    monkeypatch.setattr(QMessageBox, "question", decline)
    started = []
    monkeypatch.setattr(window, "_start_task", lambda *args: started.append(True))
    window.export_video(False)
    assert questions
    assert not started
    assert existing.read_bytes() == b"keep"


@pytest.mark.skipif(not (Path(__file__).parents[1] / "test.mp4").exists(), reason="user sample absent")
def test_preview_fallback_keeps_original_project_source(qtbot, tmp_path):
    from local_subtitle.ui.main_window import MainWindow
    from local_subtitle.media import probe
    source = Path(__file__).parents[1] / "test.mp4"
    window = MainWindow(data_root=tmp_path / "data")
    qtbot.addWidget(window)
    window.set_media(probe(source), preview=False)
    window._preview_failed("fixture: unsupported preview")
    qtbot.waitUntil(lambda: not window._busy, timeout=30000)
    preview = Path(window.player.player.source().toLocalFile())
    assert preview != source
    assert preview.exists()
    assert window.media.path == source
    assert Path(window.project.source_path) == source
    assert window.project.duration_ms == 46976


def test_cancel_keeps_completed_clip_and_previous_unfinished_clip(qtbot, tmp_path, monkeypatch):
    from local_subtitle.domain import Clip
    from local_subtitle.media import Cancelled
    from local_subtitle.ui import main_window as module
    from PySide6.QtWidgets import QMessageBox
    source = tmp_path / "source.mp4"
    source.write_bytes(b"fixture")
    window = module.MainWindow(data_root=tmp_path / "data")
    qtbot.addWidget(window)
    window.set_media(MediaInfo(source, 10000, audio_tracks=[AudioTrack(1)]), preview=False)
    window.project.clips = [Clip("a", 0, 5000, "ja", 1), Clip("b", 5000, 10000, "en", 1)]
    previous = Cue("old", "b", 6000, 7000, "old edited text")
    window.project.cues = [previous]
    window.refresh_clips()
    monkeypatch.setattr(module, "inspect_model", lambda path: None)
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.Yes)
    errors, calls = [], []
    monkeypatch.setattr(window, "show_error", errors.append)
    second_started = threading.Event()

    def recognize(media, clip, settings, cache, cancel):
        calls.append(clip.language)
        if clip.id == "a":
            return [Cue("new", "a", 100, 900, "はぁー")]
        second_started.set()
        cancel.wait(5)
        raise Cancelled("任务已取消")

    monkeypatch.setattr(module, "recognize_clip", recognize)
    window.start_recognition()
    qtbot.waitUntil(second_started.is_set, timeout=3000)
    window.cancel_task()
    qtbot.waitUntil(lambda: not window._busy, timeout=3000)
    assert calls == ["ja", "en"]
    assert {c.id for c in window.project.cues} == {"new", "old"}
    assert next(c for c in window.project.cues if c.id == "old") == previous
    assert errors and "取消" in errors[0]
    assert window.recognize_button.isEnabled()


@pytest.mark.parametrize("same_content", [True, False])
def test_relocating_project_verifies_source_and_restores_edits(qtbot, tmp_path, monkeypatch, same_content):
    from local_subtitle.domain import Project, Clip
    from local_subtitle.storage import save_project, fingerprint
    from local_subtitle.ui import main_window as module
    from PySide6.QtWidgets import QFileDialog
    original = tmp_path / "original.mp4"
    original.write_bytes(b"original content")
    saved = Project(source_path=str(original), source_fingerprint=fingerprint(original), duration_ms=10000,
                    clips=[Clip("a", 0, 10000, "ja", 1)],
                    cues=[Cue("edited", "a", 1000, 2000, "んぐっ", ["review"], True)])
    project_path = tmp_path / "saved.lsub"
    save_project(saved, project_path)
    relocated = tmp_path / "新位置.mp4"
    original.rename(relocated)
    if not same_content:
        relocated.write_bytes(b"different content")
    window = module.MainWindow(data_root=tmp_path / "data")
    qtbot.addWidget(window)
    monkeypatch.setattr(window.player, "load", lambda path: None)
    monkeypatch.setattr(module, "probe", lambda path: MediaInfo(path, 10000, audio_tracks=[AudioTrack(1)]))
    choices = iter([project_path, relocated])
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(next(choices)), ""))
    errors = []
    monkeypatch.setattr(window, "show_error", errors.append)
    window.open_project_dialog()
    qtbot.waitUntil(lambda: not window._busy, timeout=3000)
    if same_content:
        assert not errors
        assert window.project.source_path == str(relocated)
        assert window.project.cues == saved.cues
        assert window.language.currentData() == "ja"
        assert not window.dirty
    else:
        assert errors and "身份" in errors[0]
        assert window.media is None


def test_explicitly_disabled_optional_models_stay_disabled_after_restart(qtbot, tmp_path, monkeypatch):
    import json
    from local_subtitle.ui import main_window as module
    # Make bundled optional models discoverable without depending on real weights.
    monkeypatch.setattr(module, "__file__", str(tmp_path / "src/local_subtitle/ui/main_window.py"))
    for name in ("anime-whisper-int8", "audio-events"):
        folder = tmp_path / "resources/models" / name
        folder.mkdir(parents=True)
        (folder / "config.json").write_text("{}")
    data = tmp_path / "data"
    data.mkdir()
    (data / "preferences.json").write_text(json.dumps({"japanese_model_path": "", "event_model_path": "", "bgm_mode": "original"}))
    window = module.MainWindow(data_root=data)
    qtbot.addWidget(window)
    assert window.japanese_model_path.text() == ""
    assert window.event_model_path.text() == ""
    assert window.bgm_mode.currentData() == "original"


def test_resource_discovery_does_not_override_explicit_original_audio_mode(qtbot, tmp_path, monkeypatch):
    from local_subtitle.ui import main_window as module
    monkeypatch.setattr(module, "__file__", str(tmp_path / "src/local_subtitle/ui/main_window.py"))
    folder = tmp_path / "resources/models/audio-events"
    folder.mkdir(parents=True)
    (folder / "config.json").write_text("{}")
    data = tmp_path / "data"
    data.mkdir()
    (data / "preferences.json").write_text('{"bgm_mode":"original"}')
    window = module.MainWindow(data_root=data)
    qtbot.addWidget(window)
    assert window.event_model_path.text() == str(folder)
    assert window.bgm_mode.currentData() == "original"


@pytest.mark.parametrize("preferences", ["null", "[]", '{"model_path":12}', '{"bgm_mode":[]}'])
def test_invalid_preferences_do_not_prevent_startup(qtbot, tmp_path, preferences):
    from local_subtitle.ui.main_window import MainWindow
    data = tmp_path / "data"
    data.mkdir()
    (data / "preferences.json").write_text(preferences)
    window = MainWindow(data_root=data)
    qtbot.addWidget(window)
    assert window.device.currentData() == "cpu"


def test_live_subtitle_overlay_tracks_playback_position(qtbot, tmp_path):
    from local_subtitle.ui.main_window import MainWindow
    source = tmp_path / "fixture.mp4"
    source.write_bytes(b"fixture")
    window = MainWindow(data_root=tmp_path / "data")
    qtbot.addWidget(window)
    window.set_media(MediaInfo(source, 10000, audio_tracks=[AudioTrack(1)]), preview=False)
    clip = window.project.clips[0]
    window.project.cues = [
        Cue("a", clip.id, 1000, 2000, "はぁー"),
        Cue("b", clip.id, 3000, 4000, "excluded singing", excluded=True),
    ]
    window.refresh_cues()
    window._update_overlay_subtitle(1500)
    assert window.player.video.subtitle_text == "はぁー"
    window._update_overlay_subtitle(3500)
    assert window.player.video.subtitle_text == ""


def test_clear_optional_model_buttons_persist_disabled_state(qtbot, tmp_path, monkeypatch):
    from local_subtitle.ui import main_window as module
    monkeypatch.setattr(module, "__file__", str(tmp_path / "src/local_subtitle/ui/main_window.py"))
    for name in ("anime-whisper-int8", "audio-events"):
        folder = tmp_path / "resources/models" / name
        folder.mkdir(parents=True)
        (folder / "config.json").write_text("{}")
    data = tmp_path / "data"
    window = module.MainWindow(data_root=data)
    qtbot.addWidget(window)
    assert window.japanese_model_path.text() and window.event_model_path.text()
    window.clear_japanese_model()
    window.clear_event_model()
    restarted = module.MainWindow(data_root=data)
    qtbot.addWidget(restarted)
    assert restarted.japanese_model_path.text() == ""
    assert restarted.event_model_path.text() == ""
    assert restarted.bgm_mode.currentData() == "original"


def test_add_clip_replaces_default_full_with_confirmation(qtbot, tmp_path, monkeypatch):
    from local_subtitle.ui.main_window import MainWindow
    from PySide6.QtWidgets import QMessageBox
    source = tmp_path / "fixture.mp4"
    source.write_bytes(b"fixture")
    window = MainWindow(data_root=tmp_path / "data")
    qtbot.addWidget(window)
    window.set_media(MediaInfo(source, 10000, audio_tracks=[AudioTrack(1)]), preview=False)
    window.project.cues = [Cue("c1", "full", 1000, 2000, "旧全片字幕")]
    window.refresh_cues()
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.Yes)
    window.in_time.setText("00:00:02.000")
    window.out_time.setText("00:00:06.000")
    window.add_clip()
    assert len(window.project.clips) == 1
    assert (window.project.clips[0].start_ms, window.project.clips[0].end_ms) == (2000, 6000)
    assert window.project.cues == []


def test_tabs_split_into_models_and_resources_with_checkboxes(qtbot, tmp_path):
    from local_subtitle.ui.main_window import MainWindow
    window = MainWindow(data_root=tmp_path / "data")
    qtbot.addWidget(window)
    assert [window.tabs.tabText(i) for i in range(window.tabs.count())] == [
        "字幕校对 · 时间均对应原视频", "模型", "资源"
    ]
    models_tab = window.tabs.widget(1)
    resources_tab = window.tabs.widget(2)
    assert models_tab.isAncestorOf(window.model_path)
    assert models_tab.isAncestorOf(window.translator_ja_path)
    assert models_tab.isAncestorOf(window.translator_general_path)
    assert resources_tab.isAncestorOf(window.translator_api_url)
    assert resources_tab.isAncestorOf(window.download_profile)
    assert resources_tab.isAncestorOf(window.download_button)

    assert window.use_japanese_model.text() == "日语发声模型"
    assert window.use_event_model.text() == "声音辅助"
    assert window.use_separator_model.text() == "去 BGM"
    assert window.use_translator_ja.text() == "日语翻译 GGUF"
    assert window.use_translator_general.text() == "通用翻译 GGUF"

    gguf = tmp_path / "demo.gguf"
    gguf.write_bytes(b"gguf")
    window.translator_general_path.setText(str(gguf))
    assert window.use_translator_general.isChecked()
    assert window.translator_general_path.text() == str(gguf)
    window.use_translator_general.setChecked(False)
    assert window.translator_general_path.text() == ""
    assert not window.translator_general_path.isEnabled()
    assert window.translator_general_path.selected_path() == str(gguf)
    window.use_translator_general.setChecked(True)
    assert window.translator_general_path.isEnabled()
    assert window.translator_general_path.text() == str(gguf)


def test_model_history_dropdown_persists_valid_and_prunes_deleted_paths(qtbot, tmp_path, monkeypatch):
    import json
    import shutil
    from local_subtitle.ui import main_window as module
    monkeypatch.setattr(module, "__file__", str(tmp_path / "src/local_subtitle/ui/main_window.py"))
    m1 = tmp_path / "custom_models/m1"
    m2 = tmp_path / "custom_models/m2"
    m_gone = tmp_path / "custom_models/m_gone"
    for d in (m1, m2, m_gone):
        d.mkdir(parents=True)
        (d / "model.bin").write_bytes(b"ok")
    g1 = tmp_path / "custom_models/sakura.gguf"
    g_gone = tmp_path / "custom_models/old.gguf"
    g1.write_bytes(b"gguf")
    g_gone.write_bytes(b"gguf")

    data = tmp_path / "data"
    window = module.MainWindow(data_root=data)
    qtbot.addWidget(window)
    window.model_path.add_path(str(m1), select=False)
    window.model_path.add_path(str(m2), select=True)
    window.model_path.add_path(str(m_gone), select=False)
    window.translator_ja_path.add_path(str(g1), select=True)
    window.translator_ja_path.add_path(str(g_gone), select=False)
    window.use_translator_ja.setChecked(False)
    window._save_preferences()

    shutil.rmtree(m_gone)
    g_gone.unlink()

    restarted = module.MainWindow(data_root=data)
    qtbot.addWidget(restarted)
    assert restarted.model_path.text() == str(m2)
    assert set(restarted.model_path.history()) == {str(m1), str(m2)}
    assert str(m_gone) not in restarted.model_path.history()
    # Optional model remains unchecked, retains valid history, and prunes dead GGUF.
    assert not restarted.use_translator_ja.isChecked()
    assert restarted.translator_ja_path.text() == ""
    assert restarted.translator_ja_path.history() == [str(g1)]
    assert restarted.translator_ja_path.selected_path() == str(g1)
    restarted.use_translator_ja.setChecked(True)
    assert restarted.translator_ja_path.text() == str(g1)
    # Cleaned history was written back to disk.
    saved = json.loads((data / "preferences.json").read_text(encoding="utf-8"))
    assert str(m_gone) not in saved["model_history"]["baseline"]
    assert str(g_gone) not in saved["model_history"]["translator_ja"]


def test_default_flow_extracts_original_language_then_auto_translates(qtbot, tmp_path, monkeypatch):
    from local_subtitle.ui import main_window as module
    source = tmp_path / "demo.mp4"
    source.write_bytes(b"fixture")
    gguf = tmp_path / "general.gguf"
    gguf.write_bytes(b"gguf")
    window = module.MainWindow(data_root=tmp_path / "data")
    qtbot.addWidget(window)
    assert window.language.currentData() != "zh"
    assert window.auto_translate.isChecked()
    assert "翻译" in window.recognize_button.text()

    window.set_media(MediaInfo(source, 10000, audio_tracks=[AudioTrack(1, language="eng")]), preview=False)
    assert window.project.clips[0].language == "en"
    window.translator_general_path.setText(str(gguf))
    monkeypatch.setattr(module, "inspect_model", lambda path: None)
    monkeypatch.setattr(module, "recognize_clip", lambda media, clip, settings, cache, cancel: [
        Cue("c1", clip.id, 1000, 3000, "Hello there"),
        Cue("c2", clip.id, 3000, 5000, "Come closer"),
    ])
    tr_calls = []

    def fake_translate(clips, cues, settings, cancel, progress=None):
        tr_calls.append([c.text for c in cues])
        yield [(c.id, "译:" + c.text) for c in cues]

    monkeypatch.setattr(module, "translate_cues", fake_translate)
    window.start_recognition()
    qtbot.waitUntil(lambda: not window._busy, timeout=3000)
    assert tr_calls == [["Hello there", "Come closer"]]
    assert [c.translation for c in window.project.cues] == ["译:Hello there", "译:Come closer"]

    # Unchecking auto_translate runs extraction only without calling translator.
    from PySide6.QtWidgets import QMessageBox
    monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.Yes)
    window.auto_translate.setChecked(False)
    tr_calls.clear()
    window.start_recognition()
    qtbot.waitUntil(lambda: not window._busy, timeout=3000)
    assert tr_calls == []
    assert [c.translation for c in window.project.cues] == ["", ""]


def test_menus_volume_controls_add_cue_scroll_and_api_placeholders(qtbot, tmp_path):
    from local_subtitle.ui.main_window import MainWindow
    source = tmp_path / "demo.mp4"
    source.write_bytes(b"fixture")
    window = MainWindow(data_root=tmp_path / "data")
    qtbot.addWidget(window)
    window.resize(1180, 900)
    window.show()
    qtbot.waitExposed(window)
    try:
        # 1 & 2: File and Export dropdown menus
        assert [a.text() for a in window.file_menu.actions()] == ["打开视频", "打开项目", "保存项目"]
        assert [a.text() for a in window.export_menu.actions()] == ["导出原视频 SRT", "导出译文 SRT", "导出双语 SRT"]

        # 3: Volume slider and mute checkbox
        assert window.player.volume_slider.value() == 70
        assert not window.player.mute_checkbox.isChecked()
        window.player.mute_checkbox.setChecked(True)
        assert window.player.audio.isMuted()
        window.player.volume_slider.setValue(35)
        assert window.player.volume_label.text() == "35%"
        assert abs(window.player.audio.volume() - 0.35) < 0.02
        assert not window.player.mute_checkbox.isChecked()
        assert not window.player.audio.isMuted()

        # 4: add_cue selects and scrolls the newly inserted row into view
        window.set_media(MediaInfo(source, 60000, audio_tracks=[AudioTrack(1)]), preview=False)
        clip = window.project.clips[0]
        window.project.cues = [Cue(f"k{i}", clip.id, i * 1000, i * 1000 + 800, f"line {i}") for i in range(40)]
        window.refresh_cues()
        window.cue_table.scrollToBottom()
        # Player position defaults to 0 -> new cue (0..1000) sorts right after k0 (0..800) at row 1, must scroll into view
        window.add_cue()
        assert window.cue_table.currentRow() == 1
        assert window.project.cues[1].text == ""
        rect = window.cue_table.visualItemRect(window.cue_table.item(1, 2))
        assert window.cue_table.viewport().rect().intersects(rect)

        # 5: Resource tab API inputs fit all three placeholders without truncation
        window.tabs.setCurrentIndex(2)
        qtbot.wait(50)
        for field in (window.translator_api_url, window.translator_api_model, window.translator_api_key):
            need = field.fontMetrics().horizontalAdvance(field.placeholderText())
            assert field.width() >= need + 12
    finally:
        window.dirty = False


def test_playback_rate_fullscreen_frame_step_icons_and_subtitle_follow_scroll(qtbot, tmp_path):
    from PySide6.QtCore import Qt
    from local_subtitle.ui.main_window import MainWindow
    source = tmp_path / "demo.mp4"
    source.write_bytes(b"fixture")
    window = MainWindow(data_root=tmp_path / "data")
    qtbot.addWidget(window)
    window.resize(1180, 900)
    window.show()
    qtbot.waitExposed(window)
    try:
        # 1. Playback rate 5 levels + shortcuts [ and ]
        assert list(window.player.rate_actions.keys()) == [0.25, 0.5, 1.0, 1.5, 2.0]
        assert window.player.playback_rate() == 1.0 and window.player.rate_button.text() == "1x"
        window.player.rate_actions[0.25].trigger()
        assert window.player.playback_rate() == 0.25 and window.player.rate_button.text() == "0.25x"
        window.player.cycle_playback_rate(1)
        assert window.player.playback_rate() == 0.5 and window.player.rate_button.text() == "0.5x"
        window.player.set_playback_rate(2.0)
        assert window.player.playback_rate() == 2.0 and window.player.rate_button.text() == "2x"

        # 2. Fullscreen modes (in-window and monitor) + Esc exit
        window.player.action_window_fullscreen.trigger()
        assert window.fullscreen_mode == "window"
        assert not window.clip_box.isVisible() and not window.tabs.isVisible() and not window.footer_widget.isVisible()
        assert window.player.action_exit_fullscreen.isEnabled()
        qtbot.keyClick(window.player.video, Qt.Key_Escape)
        assert window.fullscreen_mode == "normal"
        assert window.clip_box.isVisible() and window.tabs.isVisible() and window.footer_widget.isVisible()

        window.set_fullscreen_mode("screen")
        assert window.fullscreen_mode == "screen"
        assert window.isFullScreen()
        window.set_fullscreen_mode("normal")
        assert window.fullscreen_mode == "normal"
        assert not window.isFullScreen()

        # 3. Frame stepping via arrow keys + text input not hijacked
        window.set_media(MediaInfo(source, 60000, audio_tracks=[AudioTrack(1)], fps=25.0), preview=False)
        assert window.player.frame_ms == 40
        seeks = []
        window.player.player.setPosition = lambda ms: seeks.append(ms)
        window.player.player.position = lambda: seeks[-1] if seeks else 1000
        window.player.player.duration = lambda: 60000
        window.player.video.setFocus()
        qtbot.keyClick(window.player.video, Qt.Key_Right)
        qtbot.keyClick(window.player.video, Qt.Key_Right)
        qtbot.keyClick(window.player.video, Qt.Key_Left)
        assert seeks == [1040, 1080, 1040]
        # While editing a QLineEdit, Left/Right must NOT trigger frame stepping
        window.in_time.setFocus()
        qtbot.keyClick(window.in_time, Qt.Key_Left)
        assert seeks == [1040, 1080, 1040]

        # 4. Universal icons and shortcut tooltips
        for btn, keyword in [
            (window.player.play_button, "Space"),
            (window.player.prev_frame_button, "←"),
            (window.player.next_frame_button, "→"),
            (window.player.rate_button, "["),
            (window.player.mute_checkbox, "M"),
            (window.player.fullscreen_button, "F11"),
        ]:
            assert not btn.icon().isNull()
            assert keyword in btn.toolTip()

        # 5. Subtitle table follows video playback position and scrolls active row into view
        clip = window.project.clips[0]
        window.project.cues = [Cue(f"c{i}", clip.id, i * 1000, i * 1000 + 900, f"line {i}") for i in range(40)]
        window.refresh_cues()
        window.cue_table.scrollToTop()
        window._update_overlay_subtitle(35200)
        assert window.cue_table._active_row == 35
        rect = window.cue_table.visualItemRect(window.cue_table.item(35, 2))
        assert window.cue_table.viewport().rect().intersects(rect)
    finally:
        window.set_fullscreen_mode("normal")
        window.dirty = False


