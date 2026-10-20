import inspect
import threading
from PySide6.QtCore import QThread, Signal


class Task(QThread):
    succeeded = Signal(object)
    item_ready = Signal(object)
    failed = Signal(str)
    message = Signal(str)

    def __init__(self, operation, parent=None):
        super().__init__(parent)
        self.operation = operation
        self.cancel = threading.Event()

    def run(self):
        try:
            result = self.operation(self.cancel, self.message.emit)
            if inspect.isgenerator(result):
                for item in result:
                    self.item_ready.emit(item)
                result = None
            self.succeeded.emit(result)
        except Exception as exc:
            self.failed.emit(str(exc) or type(exc).__name__)
