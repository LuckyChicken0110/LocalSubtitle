"""Render our own Qt window for layout QA without modifying system settings."""
from pathlib import Path
import sys
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
from local_subtitle.media import probe
from local_subtitle.storage import load_project
from local_subtitle.ui.main_window import MainWindow

root = Path(__file__).resolve().parents[1]
app = QApplication(sys.argv)
app.setStyle("Fusion")
window = MainWindow(data_root=root / "evaluation/results/gui-data")
window.set_media(probe(root / "test.mp4"))
window.project = load_project(root / "evaluation/results/ironman-cpu/test.lsub")
window.refresh_clips()
window.refresh_cues()
window.show()
window.player.player.play()


def capture():
    window.player.player.pause()
    window.grab().save(str(root / "evaluation/results/window.png"))
    window.dirty = False
    window.close()
    app.quit()


QTimer.singleShot(2000, capture)
app.exec()
