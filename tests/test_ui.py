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
