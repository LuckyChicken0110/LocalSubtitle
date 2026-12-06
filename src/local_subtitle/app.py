import os
from pathlib import Path
import sys


def resolve_app_icon_path() -> Path | None:
    candidates = []
    if getattr(sys, "frozen", False):
        meipass = Path(getattr(sys, "_MEIPASS", ""))
        candidates.extend([
            meipass / "local_subtitle/assets/icon.ico",
            meipass / "local_subtitle/assets/icon.png",
        ])
    pkg_assets = Path(__file__).resolve().parent / "assets"
    candidates.extend([pkg_assets / "icon.ico", pkg_assets / "icon.png"])
    for path in candidates:
        if path.is_file():
            return path
    return None


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "--worker":
        import json
        import traceback
        try:
            from .worker import main as worker_main
            worker_main(sys.argv[2])
        except Exception:
            request = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
            if request.get("_error_path"):
                Path(request["_error_path"]).write_text(traceback.format_exc(), encoding="utf-8")
            raise SystemExit(1)
        return
    if len(sys.argv) > 2 and sys.argv[1] == "--verify":
        from .verify import main as verify_main
        verify_main(sys.argv[2])
        return
    if os.name == "nt":
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("LocalSubtitle.Desktop.1")
        except Exception:
            pass
    from PySide6.QtCore import QCoreApplication
    from PySide6.QtGui import QIcon
    from PySide6.QtWidgets import QApplication
    from .ui.main_window import MainWindow
    QCoreApplication.setOrganizationName("LocalSubtitle")
    QCoreApplication.setApplicationName("LocalSubtitle")
    application = QApplication(sys.argv)
    application.setStyle("Fusion")
    icon_path = resolve_app_icon_path()
    if icon_path is not None:
        application.setWindowIcon(QIcon(str(icon_path)))
    window = MainWindow()
    window.show()
    if len(sys.argv) > 1:
        window.open_media_path(sys.argv[1])
    sys.exit(application.exec())


if __name__ == "__main__":
    main()
