from __future__ import annotations
import os
from pathlib import Path
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QCheckBox, QComboBox


def _norm_path(path: str) -> str:
    return os.path.normcase(os.path.normpath(str(Path(path))))


class ModelHistoryCombo(QComboBox):
    """History-backed model path selector with automatic dead-path pruning.

    Optionally binds to a QCheckBox: when unchecked, `text()` returns `""` while
    the dropdown keeps its selected path and full history intact for one-click re-enable.
    """

    changed = Signal()

    def __init__(self, *, is_file: bool = False, placeholder: str = "", checkbox: QCheckBox | None = None, parent=None):
        super().__init__(parent)
        self.is_file = is_file
        self._checkbox = checkbox
        self.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.setMinimumContentsLength(24)
        if placeholder:
            self.setPlaceholderText(placeholder)
        self.currentIndexChanged.connect(self._on_index_changed)
        if self._checkbox is not None:
            self._checkbox.toggled.connect(self._on_checked_changed)
            self.setEnabled(self._checkbox.isChecked())

    def _path_exists(self, path: str) -> bool:
        if not path:
            return False
        p = Path(path)
        return p.is_file() if self.is_file else p.is_dir()

    @staticmethod
    def _label(path: str) -> str:
        p = Path(path)
        return f"{p.name}  ({p.parent})" if p.parent and str(p.parent) != "." else p.name

    def find_path(self, path: str) -> int:
        if not path:
            return -1
        target = _norm_path(path)
        for i in range(self.count()):
            data = self.itemData(i)
            if isinstance(data, str) and _norm_path(data) == target:
                return i
        return -1

    def add_path(self, path: str, *, select: bool = False, check: bool = True) -> int:
        cleaned = (path or "").strip()
        if not cleaned:
            return -1
        idx = self.find_path(cleaned)
        if idx < 0:
            self.blockSignals(True)
            self.addItem(self._label(cleaned), cleaned)
            idx = self.count() - 1
            self.setItemData(idx, cleaned, Qt.ToolTipRole)
            self.blockSignals(False)
        if select:
            self.blockSignals(True)
            self.setCurrentIndex(idx)
            self.setToolTip(cleaned)
            self.blockSignals(False)
            if self._checkbox is not None and check:
                self._checkbox.blockSignals(True)
                self._checkbox.setChecked(True)
                self._checkbox.blockSignals(False)
                self.setEnabled(True)
        return idx

    def load_history(self, paths: list[str]) -> bool:
        """Add all valid existing paths; return True if any dead paths were pruned."""
        pruned = False
        for raw in paths:
            if not isinstance(raw, str) or not raw.strip():
                continue
            cleaned = raw.strip()
            if self._path_exists(cleaned):
                self.add_path(cleaned, select=False)
            else:
                pruned = True
        return pruned

    def prune_missing(self) -> bool:
        """Remove any entries whose paths no longer exist on disk."""
        pruned = False
        self.blockSignals(True)
        for i in range(self.count() - 1, -1, -1):
            data = self.itemData(i)
            if not isinstance(data, str) or not self._path_exists(data):
                self.removeItem(i)
                pruned = True
        self.blockSignals(False)
        return pruned

    def history(self) -> list[str]:
        return [data for i in range(self.count()) if isinstance((data := self.itemData(i)), str) and data]

    def selected_path(self) -> str:
        data = self.currentData()
        return data if isinstance(data, str) else ""

    def text(self) -> str:
        if self._checkbox is not None and not self._checkbox.isChecked():
            return ""
        return self.selected_path()

    def setText(self, path: str) -> None:
        cleaned = (path or "").strip()
        if not cleaned:
            if self._checkbox is not None:
                self._checkbox.blockSignals(True)
                self._checkbox.setChecked(False)
                self._checkbox.blockSignals(False)
                self.setEnabled(False)
            else:
                self.blockSignals(True)
                self.setCurrentIndex(-1)
                self.setToolTip("")
                self.blockSignals(False)
            return
        self.add_path(cleaned, select=True, check=True)

    def clear(self) -> None:
        self.setText("")

    def is_enabled_checked(self) -> bool:
        return True if self._checkbox is None else self._checkbox.isChecked()

    def set_enabled_checked(self, checked: bool) -> None:
        if self._checkbox is not None:
            self._checkbox.setChecked(checked)

    def _on_index_changed(self, idx: int) -> None:
        data = self.itemData(idx) if idx >= 0 else ""
        self.setToolTip(data if isinstance(data, str) else "")
        self.changed.emit()

    def _on_checked_changed(self, checked: bool) -> None:
        self.setEnabled(checked)
        if checked and self.currentIndex() < 0 and self.count() > 0:
            self.blockSignals(True)
            self.setCurrentIndex(0)
            self.setToolTip(self.selected_path())
            self.blockSignals(False)
        self.changed.emit()
