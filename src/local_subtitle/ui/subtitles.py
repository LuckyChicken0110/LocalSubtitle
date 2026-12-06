from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import QTableWidget, QTableWidgetItem, QHeaderView, QAbstractItemView
from ..timeline import format_time, parse_time


class SubtitleTable(QTableWidget):
    edited = Signal()
    invalid_edit = Signal(str)

    def __init__(self, parent=None):
        super().__init__(0, 6, parent)
        self.setHorizontalHeaderLabels(["开始（原视频）", "结束（原视频）", "原文 / 发声文字", "译文（中文）", "审核", "导出"])
        self.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        self.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.setColumnWidth(0, 128)
        self.setColumnWidth(1, 128)
        self.setColumnWidth(4, 80)
        self.setColumnWidth(5, 48)
        self.itemChanged.connect(self._edit)
        self.project = None
        self._active_row = -1

    def refresh(self, project):
        self.project = project
        self._active_row = -1
        self.blockSignals(True)
        self.setRowCount(len(project.cues))
        for row, cue in enumerate(project.cues):
            status = "已排除" if cue.excluded else "待核对" if cue.review_reasons else "正常"
            values = [format_time(cue.start_ms), format_time(cue.end_ms), cue.text, cue.translation, status, ""]
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                if col == 2 and cue.text_history:
                    entries = [entry for entry in cue.text_history if isinstance(entry, dict)
                               and isinstance(entry.get("before"), str) and isinstance(entry.get("after"), str)]
                    item.setToolTip("\n\n".join("补识别原结果：" + entry["before"] + "\n采用备选：" + entry["after"]
                                              for entry in entries))
                if col == 4:
                    item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                    item.setToolTip("\n".join(cue.review_reasons))
                    if cue.excluded:
                        item.setForeground(QColor("#808896"))
                    elif cue.review_reasons:
                        item.setForeground(QColor("#ab6500"))
                if col == 5:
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
            elif item.column() == 3:
                cue.translation = item.text()
            elif item.column() == 5:
                cue.excluded = item.checkState() != Qt.Checked
                self.blockSignals(True)
                status_item = self.item(item.row(), 4)
                status_item.setText("已排除" if cue.excluded else "待核对" if cue.review_reasons else "正常")
                status_item.setForeground(QColor("#808896") if cue.excluded else QColor("#ab6500") if cue.review_reasons else QColor())
                self.blockSignals(False)
            self.edited.emit()
        except ValueError as exc:
            self.invalid_edit.emit(str(exc))
            self.refresh(self.project)

    def selected_rows(self):
        return sorted({i.row() for i in self.selectionModel().selectedRows()})

    def set_active_row(self, row: int, *, scroll: bool = True):
        if row == self._active_row:
            return
        prev = self._active_row
        self._active_row = row if 0 <= row < self.rowCount() else -1
        self.blockSignals(True)
        clear_brush = QBrush()
        active_brush = QBrush(QColor("#e8f0fe"))
        if 0 <= prev < self.rowCount():
            for col in range(self.columnCount()):
                item = self.item(prev, col)
                if item is not None:
                    item.setBackground(clear_brush)
        if self._active_row >= 0:
            for col in range(self.columnCount()):
                item = self.item(self._active_row, col)
                if item is not None:
                    item.setBackground(active_brush)
        self.blockSignals(False)
        if scroll and self._active_row >= 0 and self.state() != QAbstractItemView.EditingState:
            item = self.item(self._active_row, 2)
            if item is not None:
                self.scrollToItem(item, QAbstractItemView.PositionAtCenter)
