import sys


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "--worker":
        import json
        import traceback
        from pathlib import Path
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
    from PySide6.QtWidgets import QApplication
    from PySide6.QtCore import QCoreApplication
    from .ui.main_window import MainWindow
    QCoreApplication.setOrganizationName("LocalSubtitle")
    QCoreApplication.setApplicationName("LocalSubtitle")
    application = QApplication(sys.argv)
    application.setStyle("Fusion")
    window = MainWindow()
    window.show()
    if len(sys.argv) > 1:
        window.open_media_path(sys.argv[1])
    sys.exit(application.exec())


if __name__ == "__main__":
    main()
