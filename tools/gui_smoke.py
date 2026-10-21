"""Render our own Qt window for layout QA without modifying system settings."""
from pathlib import Path
import sys
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QTabWidget
from local_subtitle.media import probe
from local_subtitle.storage import load_project
from local_subtitle.ui.main_window import MainWindow

root = Path(__file__).resolve().parents[1]
app = QApplication(sys.argv)
app.setStyle("Fusion")
window = MainWindow(data_root=root / "evaluation/results/gui-data")
window.set_media(probe(root / "test__.mp4"))
window.project = load_project(root / "evaluation/results/crying-anime-current/test.lsub")
window.refresh_clips()
window.refresh_cues()
window.show()
window.player.player.play()


def capture():
    window.player.player.pause()
    window.grab().save(str(root / "evaluation/results/window.png"))
    for tabs in window.findChildren(QTabWidget):
        for index in range(tabs.count()):
            if tabs.tabText(index) == "模型与资源":
                tabs.setCurrentIndex(index)
    app.processEvents()
    window.grab().save(str(root / "evaluation/results/resources-window.png"))
    window.dirty = False
    window.close()
    app.quit()


QTimer.singleShot(2000, capture)
app.exec()
