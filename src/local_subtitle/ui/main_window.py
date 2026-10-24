from __future__ import annotations
from dataclasses import replace
from pathlib import Path
import json
import sys
import unicodedata
from uuid import uuid4
from PySide6.QtCore import Qt, QStandardPaths, QTimer
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QSplitter,
    QGroupBox, QPushButton, QLabel, QLineEdit, QComboBox, QTableWidget, QTableWidgetItem,
    QFileDialog, QMessageBox, QProgressBar, QHeaderView, QAbstractItemView, QTabWidget)
from ..domain import LANGUAGES, Clip, Cue, MediaInfo, Project, Settings, validate_clips
from ..media import probe, export_clip, export_preview
from ..storage import CacheManager, atomic_write, fingerprint, load_project, save_project
from ..timeline import format_time, parse_time, render_srt
from ..recognition.pipeline import recognize_clip
from ..recognition.resources import inspect_model, inspect_event_model, download_model, PROFILES
from .player import Player
from .subtitles import SubtitleTable
from .workers import Task


class MainWindow(QMainWindow):
    def __init__(self, data_root=None):
        super().__init__()
        self.setWindowTitle("LocalSubtitle · 本地视频字幕")
        self.resize(1180, 900)
        self.data_root = Path(data_root or QStandardPaths.writableLocation(QStandardPaths.AppLocalDataLocation))
        self.data_root.mkdir(parents=True, exist_ok=True)
        self.cache = CacheManager(self.data_root / "cache")
        self.media = None
        self.project = Project()
        self.project_path = None
        self.dirty = False
        self.task = None
        self._busy = False
        self._preview_attempted = False
        self._pending_preview_error = ""
        self._make_ui()
        self._restore_preferences()
        self._set_busy(False)

    def _make_ui(self):
        toolbar = self.addToolBar("文件")
        toolbar.setMovable(False)
        self.actions = []
        for title, method in [("打开视频", self.open_media_dialog), ("打开项目", self.open_project_dialog),
                              ("保存项目", self.save_project_dialog), ("导出原视频 SRT", self.export_srt_dialog)]:
            action = QAction(title, self)
            action.triggered.connect(method)
            toolbar.addAction(action)
            self.actions.append(action)
        self.source_label = QLabel("导入视频，在本地生成字幕。裁切功能无需加载模型。")
        self.source_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        outer = QWidget()
        self.setCentralWidget(outer)
        layout = QVBoxLayout(outer)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.addWidget(self.source_label)
        split = QSplitter(Qt.Horizontal)
        self.player = Player()
        self.player.failed.connect(self._preview_failed)
        split.addWidget(self.player)
        self.clip_box = QGroupBox("片段 · 每段手动指定一种语言")
        right = QVBoxLayout(self.clip_box)
        grid = QGridLayout()
        self.in_time = QLineEdit("00:00:00.000")
        self.out_time = QLineEdit("00:00:00.000")
        self.language = QComboBox()
        for code, title in LANGUAGES.items():
            self.language.addItem(title, code)
        self.audio_track = QComboBox()
        for row, (label, widget) in enumerate([("开始", self.in_time), ("结束", self.out_time), ("语言", self.language), ("音轨", self.audio_track)]):
            grid.addWidget(QLabel(label), row, 0)
            grid.addWidget(widget, row, 1)
        for row, (text, method) in enumerate([("当前位置设为开始", lambda: self.in_time.setText(format_time(self.player.player.position()))),
                                              ("当前位置设为结束", lambda: self.out_time.setText(format_time(self.player.player.position())))]):
            button = QPushButton(text)
            button.clicked.connect(method)
            grid.addWidget(button, row, 2)
        right.addLayout(grid)
        buttons = QHBoxLayout()
        for title, method in [("添加片段", self.add_clip), ("更新选中", self.update_clip), ("删除", self.remove_clip)]:
            button = QPushButton(title)
            button.clicked.connect(lambda checked=False, f=method: self._guard(f))
            buttons.addWidget(button)
        right.addLayout(buttons)
        self.clip_table = QTableWidget(0, 3)
        self.clip_table.setHorizontalHeaderLabels(["开始", "结束", "语言 / 音轨"])
        self.clip_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.clip_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.clip_table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.clip_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.clip_table.itemSelectionChanged.connect(self.select_clip)
        right.addWidget(self.clip_table, 1)
        clip_actions = QHBoxLayout()
        for title, method in [("回放片段", self.preview_clip), ("缓存片段", lambda: self.export_video(True)), ("另存视频 + SRT", lambda: self.export_video(False))]:
            button = QPushButton(title)
            button.clicked.connect(lambda checked=False, f=method: self._guard(f))
            clip_actions.addWidget(button)
        right.addLayout(clip_actions)
        split.addWidget(self.clip_box)
        split.setSizes([650, 500])
        layout.addWidget(split, 3)
        tabs = QTabWidget()
        subtitle_page = QWidget()
        sublayout = QVBoxLayout(subtitle_page)
        sublayout.setContentsMargins(0, 6, 0, 0)
        self.cue_table = SubtitleTable()
        self.cue_table.edited.connect(self.mark_dirty)
        self.cue_table.invalid_edit.connect(self.show_error)
        self.cue_table.cellDoubleClicked.connect(lambda row, col: self.preview_cue(row))
        sublayout.addWidget(self.cue_table)
        subbuttons = QHBoxLayout()
        for title, method in [("回听选中句", self.preview_selected_cue), ("补识别选中句", self.retry_selected_cue), ("补一条字幕", self.add_cue),
                              ("删除选中字幕", self.delete_cues), ("确认已审核", self.approve_cues)]:
            button = QPushButton(title)
            button.clicked.connect(lambda checked=False, f=method: self._guard(f))
            subbuttons.addWidget(button)
        sublayout.addLayout(subbuttons)
        tabs.addTab(subtitle_page, "字幕校对 · 时间均对应原视频")
        settings_page = QWidget()
        settings = QGridLayout(settings_page)
        self.model_path = QLineEdit()
        choose = QPushButton("导入本地模型目录")
        choose.clicked.connect(self.choose_model)
        self.device = QComboBox()
        self.device.addItem("CPU（默认，无需 CUDA）", "cpu")
        self.device.addItem("CUDA（需兼容 NVIDIA 环境）", "cuda")
        self.event_model_path = QLineEdit()
        choose_events = QPushButton("导入声音辅助模型")
        choose_events.clicked.connect(self.choose_event_model)
        self.japanese_model_path = QLineEdit()
        self.japanese_model_path.setPlaceholderText("可留空；仅日语片段使用，时间轴由多语言模型独立对齐")
        choose_japanese = QPushButton("导入日语发声模型")
        choose_japanese.clicked.connect(self.choose_japanese_model)
        self.bgm_mode = QComboBox()
        self.bgm_mode.addItem("关闭辅助分析（原音识别）", "original")
        self.bgm_mode.addItem("辅助审核：保留全部文字", "review")
        self.bgm_mode.addItem("保守排除非台词候选，可恢复（实验）", "conservative")
        self.download_source = QComboBox()
        self.download_source.addItem("Hugging Face 官方", "https://huggingface.co")
        self.download_source.addItem("hf-mirror 镜像", "https://hf-mirror.com")
        self.download_profile = QComboBox()
        for key, spec in PROFILES.items():
            self.download_profile.addItem(spec["title"], key)
        self.proxy = QLineEdit()
        self.proxy.setPlaceholderText("当前下载代理，可留空；例 http://127.0.0.1:7897")
        self.download_button = QPushButton("下载所选模型")
        self.download_button.clicked.connect(self.start_download)
        self.resource_label = QLabel("模型按需加载；下载后离线识别，不上传视频。")
        self.resource_label.setWordWrap(True)
        clear = QPushButton("查看 / 清理裁切与音频缓存")
        clear.clicked.connect(self.clear_cache)
        for row, (title, widget) in enumerate([("多语言基线", self.model_path), ("计算设备", self.device),
                                                ("日语发声模型", self.japanese_model_path), ("声音辅助目录", self.event_model_path), ("BGM / 音效处理", self.bgm_mode),
                                                ("下载模型", self.download_profile), ("下载来源", self.download_source), ("HTTP 代理", self.proxy)]):
            settings.addWidget(QLabel(title), row, 0)
            settings.addWidget(widget, row, 1)
        settings.addWidget(choose, 0, 2)
        settings.addWidget(choose_japanese, 2, 2)
        settings.addWidget(choose_events, 3, 2)
        settings.addWidget(self.download_button, 8, 1)
        settings.addWidget(self.resource_label, 9, 1, 1, 2)
        settings.addWidget(clear, 10, 1)
        settings.setRowStretch(11, 1)
        tabs.addTab(settings_page, "模型与资源")
        self.tabs = tabs
        layout.addWidget(tabs, 2)
        footer = QHBoxLayout()
        self.recognize_button = QPushButton("生成全部片段字幕")
        self.recognize_button.setStyleSheet("background:#245cc5;color:white;padding:9px 24px;font-weight:600")
        self.recognize_button.clicked.connect(lambda: self._guard(self.start_recognition))
        self.retry_button = QPushButton("仅重识别选中片段")
        self.retry_button.clicked.connect(lambda: self._guard(lambda: self.start_recognition(True)))
        self.progress = QProgressBar()
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.cancel_button = QPushButton("取消任务")
        self.cancel_button.clicked.connect(self.cancel_task)
        footer.addWidget(self.recognize_button)
        footer.addWidget(self.retry_button)
        footer.addWidget(self.progress, 1)
        footer.addWidget(self.cancel_button)
        layout.addLayout(footer)
        self.statusBar().showMessage("就绪 · 环境音效不作为目标台词；歌声与特殊发声请重点回听")
        self.audio_track.currentIndexChanged.connect(self.player.set_track)

    def _restore_preferences(self):
        path = self.data_root / "preferences.json"
        saved = {}
        if path.exists():
            try:
                saved = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(saved, dict) or any(not isinstance(saved.get(key, ""), str) for key in (
                        "model_path", "event_model_path", "japanese_model_path", "bgm_mode")):
                    raise ValueError("无效的偏好设置")
                self.model_path.setText(saved.get("model_path", ""))
                self.event_model_path.setText(saved.get("event_model_path", ""))
                self.japanese_model_path.setText(saved.get("japanese_model_path", ""))
                self.bgm_mode.setCurrentIndex(max(0, self.bgm_mode.findData(saved.get("bgm_mode", "original"))))
            except (ValueError, OSError):
                saved = {}
        if not self.model_path.text():
            root = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parents[3]
            for candidate in [root / "resources/models/whisper-small", self.data_root / "models/whisper-small"]:
                if candidate.exists():
                    self.model_path.setText(str(candidate))
                    break
        if not self.event_model_path.text() and "event_model_path" not in saved:
            root = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parents[3]
            for candidate in [root / "resources/models/audio-events", self.data_root / "models/audio-events"]:
                if (candidate / "config.json").exists():
                    self.event_model_path.setText(str(candidate))
                    if "bgm_mode" not in saved:
                        self.bgm_mode.setCurrentIndex(1)
                    break
        if not self.japanese_model_path.text() and "japanese_model_path" not in saved:
            root = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parents[3]
            for candidate in [root / "resources/models/anime-whisper-int8", self.data_root / "models/anime-whisper-int8"]:
                if (candidate / "config.json").exists():
                    self.japanese_model_path.setText(str(candidate))
                    break

    def _guard(self, operation):
        try:
            operation()
        except Exception as exc:
            self.show_error(str(exc))

    def show_error(self, message):
        self.statusBar().showMessage(message[:300])
        QMessageBox.warning(self, "LocalSubtitle", message)

    def mark_dirty(self):
        self.dirty = True
        self.setWindowTitle("LocalSubtitle · 本地视频字幕 *")

    def _may_discard(self):
        return not self.dirty or QMessageBox.question(self, "未保存的修改", "放弃当前未保存修改？", QMessageBox.Yes | QMessageBox.No, QMessageBox.No) == QMessageBox.Yes

    def _set_busy(self, busy):
        self._busy = busy
        self.clip_box.setEnabled(not busy and self.media is not None)
        self.tabs.setEnabled(not busy)
        for action in self.actions:
            action.setEnabled(not busy)
        self.recognize_button.setEnabled(not busy and self.media is not None)
        self.retry_button.setEnabled(not busy and self.media is not None)
        self.cancel_button.setEnabled(busy)
        self.progress.setRange(0, 0 if busy else 1)
        if not busy:
            self.progress.setValue(0)
            if self._pending_preview_error:
                error = self._pending_preview_error
                self._pending_preview_error = ""
                QTimer.singleShot(0, lambda: self._preview_failed(error))

    def _preview_failed(self, message):
        if not self.media:
            return
        if self._preview_attempted:
            self.statusBar().showMessage(f"预览不可用，可继续识别或裁切：{message}")
            return
        if self._busy:
            self._pending_preview_error = message
            return
        self._preview_attempted = True
        media = self.media
        clip = Clip("preview-all-tracks", 0, media.duration_ms, "en", media.audio_tracks[0].index if media.audio_tracks else -1)
        target = self.cache.path(self.cache.key(media.path, clip, Settings()), ".mp4")
        def operation(cancel, progress):
            progress("原格式预览失败，正在生成保留全部音轨的本地预览缓存")
            return target if target.exists() else export_preview(media, target, cancel)
        self._start_task(operation, lambda path: self.player.load(path))

    def _start_task(self, operation, callback=None, item_callback=None):
        if self._busy:
            return
        self._set_busy(True)
        self.task = Task(operation, self)
        self.task.message.connect(self.statusBar().showMessage)
        if callback:
            self.task.succeeded.connect(lambda value: self._guard(lambda: callback(value)))
        if item_callback:
            self.task.item_ready.connect(item_callback)
        self.task.failed.connect(self.show_error)
        self.task.finished.connect(lambda: self._set_busy(False))
        self.task.start()

    def cancel_task(self):
        if self.task:
            self.task.cancel.set()
            self.statusBar().showMessage("正在取消；已完成片段的字幕会保留")

    def open_media_dialog(self):
        name, _ = QFileDialog.getOpenFileName(self, "打开视频", "", "视频 (*.mp4 *.mkv *.mov *.avi *.webm *.ts *.m4v);;全部文件 (*)")
        if name:
            self.open_media_path(name)

    def open_media_path(self, path):
        if not self._busy and self._may_discard():
            self._start_task(lambda cancel, progress: probe(Path(path)), self.set_media)

    def set_media(self, media: MediaInfo, preview=True):
        self.media = media
        self._preview_attempted = False
        self._pending_preview_error = ""
        self.project = Project(source_path=str(media.path), source_fingerprint=fingerprint(media.path), duration_ms=media.duration_ms)
        self.project_path = None
        self.dirty = False
        self.source_label.setText(f"{media.path.name}  ·  {format_time(media.duration_ms)}  ·  {len(media.audio_tracks)} 条音轨")
        self.source_label.setToolTip(str(media.path))
        self.audio_track.blockSignals(True)
        self.audio_track.clear()
        for track in media.audio_tracks:
            self.audio_track.addItem(f"#{track.index} · {track.language} · {track.title or str(track.channels) + '声道'}", track.index)
        if not media.audio_tracks:
            self.audio_track.addItem("无音轨（可裁切）", -1)
        self.audio_track.blockSignals(False)
        self.in_time.setText(format_time(0))
        self.out_time.setText(format_time(media.duration_ms))
        if media.audio_tracks:
            self.project.clips = [Clip("full", 0, media.duration_ms, self.language.currentData(), media.audio_tracks[0].index)]
        else:
            self.project.clips = [Clip("full", 0, media.duration_ms, self.language.currentData(), -1)]
        if preview:
            self.player.load(media.path)
        self.refresh_clips()
        self.refresh_cues()
        self._set_busy(self._busy)

    def _clip_from_controls(self, clip_id=None):
        if not self.media or self.audio_track.currentData() is None:
            raise ValueError("请先导入带音轨的视频")
        return Clip(clip_id or uuid4().hex, parse_time(self.in_time.text()), parse_time(self.out_time.text()),
                    self.language.currentData(), self.audio_track.currentData())

    def add_clip(self):
        candidate = self._clip_from_controls()
        existing = [c for c in self.project.clips if not (c.id == "full" and c.start_ms == 0 and c.end_ms == self.media.duration_ms)]
        if any(c.id == "full" for c in self.project.clips) and self.project.cues:
            raise ValueError("已有全片字幕，请先保存项目并删除全片片段，再重新切片")
        validate_clips(existing + [candidate], self.media.duration_ms)
        self.project.clips = sorted(existing + [candidate], key=lambda c: c.start_ms)
        self.refresh_clips()
        self.mark_dirty()

    def selected_clip(self):
        row = self.clip_table.currentRow()
        if row < 0 or row >= len(self.project.clips):
            raise ValueError("请先选择一个片段")
        return self.project.clips[row]

    def update_clip(self):
        old = self.selected_clip()
        if any(c.clip_id == old.id for c in self.project.cues):
            if QMessageBox.question(self, "更新片段", "修改边界、语言或音轨会清除该片段字幕，继续？") != QMessageBox.Yes:
                return
        new = self._clip_from_controls(uuid4().hex if old.id == "full" else old.id)
        clips = [new if c.id == old.id else c for c in self.project.clips]
        validate_clips(clips, self.media.duration_ms)
        self.project.clips = sorted(clips, key=lambda c: c.start_ms)
        self.project.cues = [c for c in self.project.cues if c.clip_id != old.id]
        self.refresh_clips()
        self.refresh_cues()
        self.mark_dirty()

    def remove_clip(self):
        clip = self.selected_clip()
        if any(c.clip_id == clip.id for c in self.project.cues) and QMessageBox.question(self, "删除片段", "同时删除这个片段的字幕？") != QMessageBox.Yes:
            return
        self.project.clips = [c for c in self.project.clips if c.id != clip.id]
        self.project.cues = [c for c in self.project.cues if c.clip_id != clip.id]
        self.refresh_clips()
        self.refresh_cues()
        self.mark_dirty()

    def refresh_clips(self):
        self.clip_table.blockSignals(True)
        self.clip_table.setRowCount(len(self.project.clips))
        for row, clip in enumerate(self.project.clips):
            for col, value in enumerate([format_time(clip.start_ms), format_time(clip.end_ms), f"{LANGUAGES[clip.language]} / #{clip.audio_stream_index}"]):
                self.clip_table.setItem(row, col, QTableWidgetItem(value))
        self.clip_table.blockSignals(False)
        if self.project.clips:
            self.clip_table.selectRow(0)
            self.select_clip()

    def select_clip(self):
        if self.clip_table.currentRow() < 0:
            return
        clip = self.selected_clip()
        self.in_time.setText(format_time(clip.start_ms))
        self.out_time.setText(format_time(clip.end_ms))
        self.language.setCurrentIndex(self.language.findData(clip.language))
        self.audio_track.setCurrentIndex(self.audio_track.findData(clip.audio_stream_index))
        self.player.set_track(self.audio_track.currentIndex())

    def preview_clip(self):
        clip = self.selected_clip()
        ordinal = self.audio_track.findData(clip.audio_stream_index)
        self.audio_track.setCurrentIndex(ordinal)
        self.player.set_track(ordinal)
        self.player.play_range(clip.start_ms, clip.end_ms)

    def refresh_cues(self):
        self.project.cues.sort(key=lambda c: (c.start_ms, c.end_ms))
        self.cue_table.refresh(self.project)

    def preview_cue(self, row):
        if 0 <= row < len(self.project.cues):
            cue = self.project.cues[row]
            clip = next(c for c in self.project.clips if c.id == cue.clip_id)
            self.clip_table.selectRow(next(i for i, c in enumerate(self.project.clips) if c.id == clip.id))
            self.select_clip()
            self.player.play_range(max(clip.start_ms, cue.start_ms - 200), min(clip.end_ms, cue.end_ms + 200))

    def preview_selected_cue(self):
        rows = self.cue_table.selected_rows()
        if rows:
            self.preview_cue(rows[0])

    def retry_selected_cue(self):
        if self._busy:
            return
        rows = self.cue_table.selected_rows()
        if not self.media or len(rows) != 1:
            raise ValueError("请只选中一条需要补识别的字幕")
        cue = self.project.cues[rows[0]]
        owner = next(c for c in self.project.clips if c.id == cue.clip_id)
        retry_clip = Clip("cue-retry-" + cue.id, cue.start_ms, cue.end_ms, owner.language, owner.audio_stream_index)
        settings = replace(self._settings(), japanese_model_path="")
        inspect_model(Path(settings.model_path))
        media = self.media

        def operation(cancel, progress):
            progress("正在用通用模型补识别选中句；原结果保留，完成后可查看备选")
            return recognize_clip(media, retry_clip, settings, self.cache, cancel)

        def accept(results):
            candidate = "\n".join(c.text for c in results if c.text.strip()).strip()
            if not candidate or not any(unicodedata.category(c)[0] in {"L", "N"} for c in candidate):
                self.statusBar().showMessage("本次未得到备选文字，原结果已保留；可回听手动补录")
                return
            if candidate == cue.text:
                self.statusBar().showMessage("备选文字与原结果相同，未作修改")
                return
            if QMessageBox.question(self, "查看补识别备选",
                    f"原结果：{cue.text}\n\n备选文字：{candidate}\n\n备选也可能有错。采用这段文字？时间和导出勾选保持原状。",
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
                self.statusBar().showMessage("未采用备选，原结果已保留")
                return
            original = cue.text
            # Keep durable audit evidence separate from review flags, which
            # are intentionally cleared by "确认已审核". The opaque evidence
            # dict preserves compatibility with existing version-1 projects.
            history = cue.audio_event.get("_text_retry_history", [])
            if not isinstance(history, list):
                history = []
            cue.audio_event = {**cue.audio_event, "_text_retry_history": [*history,
                {"before": original, "after": candidate}]}
            cue.text = candidate
            cue.review_reasons = [("补识别前提示：" + reason if reason.startswith("仅有标点或符号") else reason)
                                  for reason in cue.review_reasons]
            cue.review_reasons.append("补识别原结果：" + original)
            cue.review_reasons.append("已采用同语言通用模型备选，请回听审核发声与边界")
            self.refresh_cues()
            self.mark_dirty()
            self.statusBar().showMessage("已采用补识别备选；鼠标停在原文上可查看历史，请回听确认")

        self._start_task(operation, accept)

    def add_cue(self):
        clip = self.selected_clip()
        start = max(clip.start_ms, min(self.player.player.position(), clip.end_ms - 1))
        self.project.cues.append(Cue(uuid4().hex, clip.id, start, min(start + 1000, clip.end_ms), "", ["手动补录发声文字"]))
        self.refresh_cues()
        self.mark_dirty()

    def delete_cues(self):
        rows = self.cue_table.selected_rows()
        self.project.cues = [cue for i, cue in enumerate(self.project.cues) if i not in rows]
        self.refresh_cues()
        self.mark_dirty()

    def approve_cues(self):
        for i in self.cue_table.selected_rows():
            self.project.cues[i].review_reasons.clear()
        self.refresh_cues()
        self.mark_dirty()

    def _settings(self):
        return Settings(model_path=self.model_path.text().strip(), device=self.device.currentData(),
                        bgm_mode=self.bgm_mode.currentData(), event_model_path=self.event_model_path.text().strip(),
                        japanese_model_path=self.japanese_model_path.text().strip())

    def _save_preferences(self):
        atomic_write(self.data_root / "preferences.json", json.dumps({"model_path": self.model_path.text().strip(),
            "event_model_path": self.event_model_path.text().strip(), "bgm_mode": self.bgm_mode.currentData(),
            "japanese_model_path": self.japanese_model_path.text().strip()}))

    def start_recognition(self, selected_only=False):
        selected = self.selected_clip()
        pending = self._clip_from_controls(selected.id)
        if pending != selected:
            if len(self.project.clips) == 1 and selected.id == "full" and not self.project.cues:
                validate_clips([pending], self.media.duration_ms)
                self.project.clips = [pending]
                self.refresh_clips()
            else:
                raise ValueError("当前片段设置已修改，请先点“更新选中”保存，再开始识别")
        clips = [replace(self.selected_clip())] if selected_only else [replace(c) for c in self.project.clips]
        if not clips:
            raise ValueError("请添加至少一个片段")
        validate_clips(clips, self.media.duration_ms)
        if any(c.audio_stream_index < 0 for c in clips):
            raise ValueError("该视频没有音轨，不能语音识别；可继续使用裁切功能")
        settings = self._settings()
        inspect_model(Path(settings.model_path))
        if self.project.cues and QMessageBox.question(self, "重新识别", "已完成的新结果将替换对应片段的已有字幕，继续？") != QMessageBox.Yes:
            return
        self.project.settings = settings
        self._save_preferences()
        media = self.media
        def operation(cancel, progress):
            for i, clip in enumerate(clips, 1):
                progress(f"识别片段 {i}/{len(clips)} · {LANGUAGES[clip.language]} · {settings.device}；可随时取消")
                cues = recognize_clip(media, clip, settings, self.cache, cancel)
                if not cues:
                    cues = [Cue(uuid4().hex, clip.id, clip.start_ms, clip.end_ms, "", ["未识别到文字，请回听是否遗漏人物发声"])]
                yield (clip.id, cues)
        def accept(item):
            clip_id, cues = item
            self.project.cues = [c for c in self.project.cues if c.clip_id != clip_id] + cues
            self.refresh_cues()
            self.mark_dirty()
        self._start_task(operation, lambda _: self.statusBar().showMessage("识别完成 · 请重点回听人物发声和背景歌声，字幕尚未人工校对"), accept)

    def choose_model(self):
        path = QFileDialog.getExistingDirectory(self, "选择 CTranslate2 Whisper 模型目录")
        if path:
            self._guard(lambda: self._accept_model(path))

    def _accept_model(self, path):
        info = inspect_model(Path(path))
        self.model_path.setText(info["path"])
        self.resource_label.setText(f"本地模型可用 · {info['bytes'] / 1048576:.1f} MiB；实际兼容性在首次加载时验证")
        self._save_preferences()

    def choose_event_model(self):
        path = QFileDialog.getExistingDirectory(self, "选择声音辅助模型目录")
        if path:
            self._guard(lambda: self._accept_event_model(path))

    def _accept_event_model(self, path):
        info = inspect_event_model(Path(path))
        self.event_model_path.setText(info["path"])
        self.bgm_mode.setCurrentIndex(1)
        self.resource_label.setText("声音辅助模型已导入；默认只提示审核，不自动删除文字")
        self._save_preferences()

    def choose_japanese_model(self):
        path = QFileDialog.getExistingDirectory(self, "选择可选日语发声模型目录")
        if path:
            self._guard(lambda: self._accept_japanese_model(path))

    def _accept_japanese_model(self, path):
        info = inspect_model(Path(path))
        self.japanese_model_path.setText(info["path"])
        self.resource_label.setText("日语发声模型已导入；日语片段将用多语言基线做独立对齐，其他语言不变")
        self._save_preferences()

    def start_download(self):
        profile = self.download_profile.currentData()
        spec = PROFILES[profile]
        parent = QFileDialog.getExistingDirectory(self, f"选择模型存放位置（将新建 {spec['folder']} 子目录）", str(self.data_root))
        if not parent:
            return
        endpoint, proxy = self.download_source.currentData(), self.proxy.text().strip()
        target = Path(parent) / spec["folder"]
        callback = self._accept_event_model if spec.get("kind") == "events" else self._accept_japanese_model if profile == "anime-int8" else self._accept_model
        self._start_task(lambda cancel, progress: download_model(target, cancel=cancel, endpoint=endpoint, proxy=proxy, progress=progress, profile=profile), callback)

    def export_video(self, cached):
        clip = replace(self.selected_clip())
        if cached:
            target = self.cache.path(self.cache.key(self.media.path, clip, Settings()), ".mp4")
        else:
            name, _ = QFileDialog.getSaveFileName(self, "另存片段（MP4，配套字幕从零开始）", self.media.path.stem + "-clip.mp4", "MP4 (*.mp4)")
            if not name:
                return
            target = Path(name)
            if target.suffix.lower() != ".mp4":
                target = target.with_suffix(".mp4")
                if target.exists() and QMessageBox.question(self, "覆盖视频", f"实际导出文件 {target.name} 已存在，是否覆盖？", QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
                    return
            if target.with_suffix(".srt").exists() and QMessageBox.question(self, "覆盖字幕", "同名 SRT 已存在，是否覆盖？") != QMessageBox.Yes:
                return
        media = self.media
        srt = render_srt([c for c in self.project.cues if c.clip_id == clip.id], clip.start_ms, clip.end_ms)
        def operation(cancel, progress):
            progress("正在精确裁切并重新编码；原视频保持不变")
            result = export_clip(media, clip, target, cancel)
            if not cached:
                atomic_write(target.with_suffix(".srt"), srt)
            return result
        self._start_task(operation, lambda result: self.statusBar().showMessage(f"{'已缓存' if cached else '已另存（字幕从零开始）'}：{result}"))

    def export_srt_dialog(self):
        if not self.media:
            return
        name, _ = QFileDialog.getSaveFileName(self, "导出原视频时间轴 SRT", self.media.path.stem + ".srt", "SubRip (*.srt)")
        if name:
            def write():
                target = Path(name)
                if target.resolve() == self.media.path.resolve():
                    raise ValueError("字幕不能覆盖原视频")
                atomic_write(target, render_srt(self.project.cues, end_ms=self.media.duration_ms))
                self.statusBar().showMessage(f"已导出原视频时间轴字幕：{target}")
            self._guard(write)

    def save_project_dialog(self):
        if not self.media:
            return
        name, _ = QFileDialog.getSaveFileName(self, "保存项目", str(self.project_path or self.media.path.with_suffix(".lsub")), "LocalSubtitle (*.lsub)")
        if name:
            def write():
                self.project.settings = self._settings()
                save_project(self.project, Path(name))
                self.project_path = Path(name)
                self.dirty = False
                self.setWindowTitle("LocalSubtitle · 本地视频字幕")
                self.statusBar().showMessage(f"项目已保存：{name}")
            self._guard(write)

    def open_project_dialog(self):
        if not self._may_discard():
            return
        name, _ = QFileDialog.getOpenFileName(self, "打开项目", "", "LocalSubtitle (*.lsub)")
        if not name:
            return
        def prepare():
            project = load_project(Path(name))
            source = Path(project.source_path)
            if not source.exists():
                located, _ = QFileDialog.getOpenFileName(self, "原视频已移动，请重新定位")
                if not located:
                    return
                source = Path(located)
            def load(cancel, progress):
                media = probe(source)
                if media.duration_ms != project.duration_ms or fingerprint(source) != project.source_fingerprint:
                    raise ValueError("文件身份或时长与项目不符，请选择原视频")
                return media
            def accept(media):
                self.set_media(media)
                project.source_path = str(media.path)
                self.project = project
                self.project_path = Path(name)
                self.model_path.setText(project.settings.model_path)
                self.device.setCurrentIndex(self.device.findData(project.settings.device))
                self.event_model_path.setText(project.settings.event_model_path)
                self.japanese_model_path.setText(project.settings.japanese_model_path)
                self.bgm_mode.setCurrentIndex(self.bgm_mode.findData(project.settings.bgm_mode))
                self.refresh_clips()
                self.refresh_cues()
            self._start_task(load, accept)
        self._guard(prepare)

    def clear_cache(self):
        size = self.cache.size() / 1048576
        if QMessageBox.question(self, "缓存", f"当前缓存 {size:.1f} MiB。清理后可重新生成；另存的视频不受影响。\n是否清理？") == QMessageBox.Yes:
            self._guard(lambda: self.statusBar().showMessage(f"已清理 {self.cache.clear_owned_cache() / 1048576:.1f} MiB"))

    def closeEvent(self, event):
        if self._busy:
            self.cancel_task()
            self.statusBar().showMessage("已请求取消，请等待任务停止后关闭窗口")
            event.ignore()
            return
        if self.isVisible() and not self._may_discard():
            event.ignore()
            return
        self.player.player.stop()
        event.accept()
