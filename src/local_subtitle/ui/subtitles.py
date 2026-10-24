from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QTableWidget, QTableWidgetItem, QHeaderView, QAbstractItemView
from ..timeline import format_time, parse_time


class SubtitleTable(QTableWidget):
    edited = Signal()
    invalid_edit = Signal(str)

    def __init__(self, parent=None):
        super().__init__(0, 5, parent)
        self.setHorizontalHeaderLabels(["开始（原视频）", "结束（原视频）", "原文 / 发声文字", "审核", "导出"])
        self.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.setColumnWidth(0, 135)
        self.setColumnWidth(1, 135)
        self.setColumnWidth(3, 110)
        self.setColumnWidth(4, 50)
        self.itemChanged.connect(self._edit)
        self.project = None

    def refresh(self, project):
        self.project = project
        self.blockSignals(True)
        self.setRowCount(len(project.cues))
        for row, cue in enumerate(project.cues):
            values = [format_time(cue.start_ms), format_time(cue.end_ms), cue.text, "已排除" if cue.excluded else "待回听" if cue.review_reasons else "已审核", ""]
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                if col == 2:
                    history = cue.audio_event.get("_text_retry_history", [])
                    if isinstance(history, list):
                        entries = [entry for entry in history if isinstance(entry, dict)
                                   and isinstance(entry.get("before"), str) and isinstance(entry.get("after"), str)]
                        item.setToolTip("\n\n".join("补识别原结果：" + entry["before"] + "\n采用备选：" + entry["after"]
                                                  for entry in entries))
                if col == 3:
                    item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                    item.setToolTip("\n".join(cue.review_reasons))
                    if cue.review_reasons:
                        item.setForeground(QColor("#ab6500"))
                if col == 4:
                    item.setFlags((item.flags() & ~Qt.ItemIsEditable) | Qt.ItemIsUserCheckable)
                    item.setCheckState(Qt.Unchecked if cue.excluded else Qt.Checked)
                    item.setToolTip("取消勾选即排除 SRT 导出；重新勾选可恢复")
                self.setItem(row, col, item)
        self.blockSignals(False)

    def _edit(self, item):
        cue = self.project.cues[item.row()]
        clip = next(c for c in self.project.clips if c.id == cue.clip_id)
        try:
            if item.column() == 0:
                value = parse_time(item.text())
                if not clip.start_ms <= value < cue.end_ms:
                    raise ValueError("开始时间应位于所属片段内，且早于结束时间")
                cue.start_ms = value
            elif item.column() == 1:
                value = parse_time(item.text())
                if not cue.start_ms < value <= clip.end_ms:
                    raise ValueError("结束时间应位于所属片段内，且晚于开始时间")
                cue.end_ms = value
            elif item.column() == 2:
                cue.text = item.text()
            elif item.column() == 4:
                cue.excluded = item.checkState() != Qt.Checked
                self.blockSignals(True)
                self.item(item.row(), 3).setText("已排除" if cue.excluded else "待回听" if cue.review_reasons else "已审核")
                self.blockSignals(False)
            self.edited.emit()
        except ValueError as exc:
            self.invalid_edit.emit(str(exc))
            self.refresh(self.project)

    def selected_rows(self):
        return sorted({i.row() for i in self.selectionModel().selectedRows()})
