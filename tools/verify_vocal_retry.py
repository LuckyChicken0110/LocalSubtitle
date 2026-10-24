"""Exercise native-window retry with real audio/models and simulated adoption."""
import argparse
import json
import os
from pathlib import Path
import time
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtGui import QFont, QFontDatabase
from PySide6.QtWidgets import QApplication, QMessageBox
from local_subtitle.domain import Cue
from local_subtitle.media import probe
from local_subtitle.storage import atomic_write, save_project, load_project
from local_subtitle.timeline import render_srt
from local_subtitle.ui.main_window import MainWindow

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
args = parser.parse_args()
target = root / f"evaluation/results/vocal-retry-ui-{args.device}"
target.mkdir(exist_ok=True)
app = QApplication.instance() or QApplication([])
# The offscreen Qt platform lacks Windows' native font discovery. Load the
# installed CJK font explicitly for this QA process, without changing the app.
font = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts/msyh.ttc"
if font.exists():
    font_id = QFontDatabase.addApplicationFont(str(font))
    families = QFontDatabase.applicationFontFamilies(font_id)
    if families:
        app.setFont(QFont(families[0], 9))
report = {"scope": "Actual native Qt task plus real small inference; adoption and review approval simulated, not human listening judgement",
          "device": args.device,
          "phonetic_quality_accepted": False, "cases": []}
old_question = QMessageBox.question
try:
    for speaker in ("F1", "M2"):
        identity = speaker + "_sad_regular_43"
        source = root / f"evaluation/audio/jvnv/jvnv_v1/{speaker}/sad/regular/{identity}.wav"
        labels = root / f"evaluation/audio/jvnv/jvnv_v1/nv_label/{speaker}/{identity}.txt"
        start, end = map(float, labels.read_text().split()[:2])
        window = MainWindow(data_root=target / speaker)
        window.set_media(probe(source), preview=False)
        window.project.clips[0].language = "ja"
        window.refresh_clips()
        cue = Cue(identity, window.project.clips[0].id, round(start * 1000), round(end * 1000), "…",
                  ["仅有标点或符号，未识别出文字"])
        window.project.cues = [cue]
        window.refresh_cues()
        window.cue_table.selectRow(0)
        window.model_path.setText(str(root / "resources/models/whisper-small"))
        window.japanese_model_path.setText(str(root / "resources/models/anime-whisper-int8"))
        window.device.setCurrentIndex(window.device.findData(args.device))
        window.bgm_mode.setCurrentIndex(window.bgm_mode.findData("original"))
        prompts, errors = [], []
        def question(*args):
            prompts.append(args[2])
            assert cue.text == "…"
            return QMessageBox.Yes
        QMessageBox.question = question
        window.show_error = errors.append
        loop = QEventLoop()
        watchdog = QTimer()
        watchdog.setSingleShot(True)
        timed_out = []
        def timeout():
            timed_out.append(True)
            window.cancel_task()
        watchdog.timeout.connect(timeout)
        watcher = QTimer()
        watcher.setInterval(25)
        watcher.timeout.connect(lambda: loop.quit() if not window._busy else None)
        started = time.monotonic()
        window.retry_selected_cue()
        watchdog.start(180000)
        watcher.start()
        loop.exec()
        watchdog.stop()
        watcher.stop()
        assert not errors and not timed_out, errors
        assert prompts and "は" in cue.text and cue.text != "…"
        assert (cue.start_ms, cue.end_ms) == (round(start * 1000), round(end * 1000))
        assert any("原结果：…" in reason for reason in cue.review_reasons)
        path = target / (identity + ".lsub")
        save_project(window.project, path)
        restored = load_project(path)
        assert restored.cues == window.project.cues
        window.cue_table.selectRow(0)
        window.approve_cues()
        assert not cue.review_reasons
        save_project(window.project, path)
        window.project = load_project(path)
        window.refresh_cues()
        assert window.cue_table.item(0, 3).text() == "已审核"
        assert "原结果：…" in window.cue_table.item(0, 2).toolTip()
        restored = window.project
        srt = render_srt(restored.cues)
        assert cue.text in srt and "…" not in srt
        atomic_write(target / (identity + ".srt"), srt)
        report["cases"].append({"id": identity, "before": "…", "after": cue.text,
            "seconds": time.monotonic() - started, "source_start_ms": cue.start_ms, "source_end_ms": cue.end_ms,
            "original_retained": True, "project_roundtrip": True, "srt_text_verified": True,
            "review_approval_preserves_history": True})
        window.dirty = False
        if speaker == "F1":
            window.show()
            app.processEvents()
            window.grab().save(str(target / "retry-window.png"))
        window.close()
        window.deleteLater()
        app.processEvents()
        print(json.dumps(report["cases"][-1], ensure_ascii=True), flush=True)
finally:
    QMessageBox.question = old_question
atomic_write(target / "report.json", json.dumps(report, ensure_ascii=False, indent=2))
