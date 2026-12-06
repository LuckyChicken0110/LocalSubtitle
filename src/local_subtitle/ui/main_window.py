from __future__ import annotations
from dataclasses import replace
from pathlib import Path
import json
import sys
import unicodedata
from uuid import uuid4
from PySide6.QtCore import QEvent, Qt, QStandardPaths, QTimer
from PySide6.QtGui import QAction, QIcon, QKeySequence, QShortcut
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QSplitter,
    QGroupBox, QPushButton, QLabel, QLineEdit, QTextEdit, QPlainTextEdit, QAbstractSpinBox, QComboBox, QCheckBox,
    QTableWidget, QTableWidgetItem, QFileDialog, QMessageBox, QProgressBar, QHeaderView, QAbstractItemView, QTabWidget)
from ..domain import LANGUAGES, Clip, Cue, MediaInfo, Project, Settings, validate_clips
from ..media import probe, export_clip, export_preview
from ..storage import CacheManager, atomic_write, fingerprint, load_project, save_project
from ..timeline import format_time, parse_time, render_srt
from ..translation import translate_cues
from ..recognition.pipeline import recognize_clip
from ..recognition.resources import inspect_model, inspect_event_model, inspect_separator_model, download_model, PROFILES
from .model_selector import ModelHistoryCombo
from .player import Player
from .subtitles import SubtitleTable
from .workers import Task


_LANGUAGE_ORDER = ("ja", "en", "ko", "zh")
_TRACK_LANG_MAP = {
    "ja": "ja", "jpn": "ja", "jp": "ja",
    "en": "en", "eng": "en",
    "ko": "ko", "kor": "ko",
    "zh": "zh", "zho": "zh", "chi": "zh", "cmn": "zh",
}


def _map_track_language(code: str) -> str | None:
    key = (code or "").strip().lower().split("-")[0].split("_")[0]
    return _TRACK_LANG_MAP.get(key)


class MainWindow(QMainWindow):
    def __init__(self, data_root=None):
        super().__init__()
        self.setWindowTitle("LocalSubtitle · 本地视频字幕")
        self.resize(1180, 900)
        from ..app import resolve_app_icon_path
        icon_path = resolve_app_icon_path()
        if icon_path is not None:
            self.setWindowIcon(QIcon(str(icon_path)))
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
        self.fullscreen_mode = "normal"
        self._pre_fullscreen_maximized = False
        self._last_followed_cue_id: str | None = None
        self._make_ui()
        self._restore_preferences()
        self._connect_preference_signals()
        self._set_busy(False)
        app = QApplication.instance()
        if app is not None:
            app.installEventFilter(self)

    def _make_ui(self):
        self.actions = []
        menubar = self.menuBar()
        self.file_menu = menubar.addMenu("文件")
        for title, method in [("打开视频", self.open_media_dialog), ("打开项目", self.open_project_dialog),
                              ("保存项目", self.save_project_dialog)]:
            action = QAction(title, self)
            action.triggered.connect(method)
            self.file_menu.addAction(action)
            self.actions.append(action)
        self.export_menu = menubar.addMenu("导出")
        for title, method in [("导出原视频 SRT", lambda: self.export_srt_dialog("original")),
                              ("导出译文 SRT", lambda: self.export_srt_dialog("translation")),
                              ("导出双语 SRT", lambda: self.export_srt_dialog("bilingual"))]:
            action = QAction(title, self)
            action.triggered.connect(method)
            self.export_menu.addAction(action)
            self.actions.append(action)
        self.source_label = QLabel("导入视频，在本地生成字幕。裁切功能无需加载模型。")
        self.source_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        outer = QWidget()
        self.setCentralWidget(outer)
        layout = QVBoxLayout(outer)
        layout.setContentsMargins(16, 12, 16, 12)
        self.main_layout = layout
        layout.addWidget(self.source_label)
        split = QSplitter(Qt.Horizontal)
        self.player = Player()
        self.player.failed.connect(self._preview_failed)
        self.player.position_changed.connect(self._update_overlay_subtitle)
        self.player.fullscreen_requested.connect(self.set_fullscreen_mode)
        split.addWidget(self.player)
        self.clip_box = QGroupBox("片段 · 选择视频原声语言（非中文默认提取后自动翻译）")
        right = QVBoxLayout(self.clip_box)
        grid = QGridLayout()
        self.in_time = QLineEdit("00:00:00.000")
        self.out_time = QLineEdit("00:00:00.000")
        self.language = QComboBox()
        self.language.setToolTip("请选择视频里人物实际说的语言；非中文片段默认提取原文后再上下文翻译为中文")
        for code in _LANGUAGE_ORDER:
            self.language.addItem(LANGUAGES[code], code)
        self.audio_track = QComboBox()
        for row, (label, widget) in enumerate([("开始", self.in_time), ("结束", self.out_time), ("原声语言", self.language), ("音轨", self.audio_track)]):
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
        for title, method in [("回听选中句", self.preview_selected_cue), ("补识别选中句", self.retry_selected_cue),
                              ("上下文翻译全部", self.start_translation), ("补一条字幕", self.add_cue),
                              ("删除选中字幕", self.delete_cues), ("确认已审核", self.approve_cues)]:
            button = QPushButton(title)
            button.clicked.connect(lambda checked=False, f=method: self._guard(f))
            subbuttons.addWidget(button)
        self.overlay_mode = QComboBox()
        self.overlay_mode.addItem("画面预览：双语", "bilingual")
        self.overlay_mode.addItem("画面预览：仅原文", "original")
        self.overlay_mode.addItem("画面预览：仅译文", "translation")
        self.overlay_mode.currentIndexChanged.connect(lambda: self._update_overlay_subtitle(self.player.player.position()))
        subbuttons.addWidget(self.overlay_mode)
        sublayout.addLayout(subbuttons)
        tabs.addTab(subtitle_page, "字幕校对 · 时间均对应原视频")
        models_page = QWidget()
        models = QGridLayout(models_page)
        self.model_path = ModelHistoryCombo(is_file=False, placeholder="请选择或导入 CTranslate2 Whisper 模型目录")
        choose = QPushButton("导入本地模型目录")
        choose.clicked.connect(self.choose_model)
        self.device = QComboBox()
        self.device.addItem("CPU（默认，无需 CUDA）", "cpu")
        self.device.addItem("CUDA（需兼容 NVIDIA 环境）", "cuda")

        self.use_japanese_model = QCheckBox("日语发声模型")
        self.use_japanese_model.setToolTip("仅日语片段使用，时间轴由多语言模型对齐；不勾选则直接使用多语言基线")
        self.japanese_model_path = ModelHistoryCombo(is_file=False, placeholder="可选日语发声模型目录", checkbox=self.use_japanese_model)
        choose_japanese = QPushButton("导入日语发声模型")
        choose_japanese.clicked.connect(self.choose_japanese_model)

        self.use_event_model = QCheckBox("声音辅助")
        self.use_event_model.setToolTip("基于 AudioSet AST 检测呼吸/哭笑/纯歌声与环境音")
        self.event_model_path = ModelHistoryCombo(is_file=False, placeholder="可选声音辅助模型目录", checkbox=self.use_event_model)
        choose_events = QPushButton("导入声音辅助")
        choose_events.clicked.connect(self.choose_event_model)

        self.use_separator_model = QCheckBox("去 BGM")
        self.use_separator_model.setToolTip("启用后可分离背景音乐并区分纯歌声/环境音")
        self.separator_model_path = ModelHistoryCombo(is_file=False, placeholder="可选去 BGM 分离模型目录", checkbox=self.use_separator_model)
        choose_separator = QPushButton("导入去 BGM")
        choose_separator.clicked.connect(self.choose_separator_model)

        self.bgm_mode = QComboBox()
        self.bgm_mode.addItem("关闭声音辅助（原音识别）", "original")
        self.bgm_mode.addItem("声音辅助：标记待核对（保留全部文字）", "review")
        self.bgm_mode.addItem("声音辅助：保守过滤环境音与纯歌声（可恢复）", "conservative")
        self.bgm_mode.addItem("去 BGM 音乐分离 + 声音辅助（保留发声，可恢复）", "separate")

        self.use_translator_ja = QCheckBox("日语翻译 GGUF")
        self.use_translator_ja.setToolTip("日译中专用本地 GGUF 模型（如 Sakura-7B）")
        self.translator_ja_path = ModelHistoryCombo(is_file=True, placeholder="可选 .gguf；日译中专用", checkbox=self.use_translator_ja)
        choose_tr_ja = QPushButton("选择日语翻译")
        choose_tr_ja.clicked.connect(self.choose_translator_ja)

        self.use_translator_general = QCheckBox("通用翻译 GGUF")
        self.use_translator_general.setToolTip("英/韩/通用本地 GGUF 模型（如 Qwen2.5-7B-abliterated）")
        self.translator_general_path = ModelHistoryCombo(is_file=True, placeholder="可选 .gguf；英/韩/通用翻译", checkbox=self.use_translator_general)
        choose_tr_gen = QPushButton("选择通用翻译")
        choose_tr_gen.clicked.connect(self.choose_translator_general)

        model_rows = [
            (QLabel("多语言基线"), self.model_path, choose),
            (QLabel("计算设备"), self.device, None),
            (self.use_japanese_model, self.japanese_model_path, choose_japanese),
            (self.use_event_model, self.event_model_path, choose_events),
            (self.use_separator_model, self.separator_model_path, choose_separator),
            (QLabel("BGM / 音效处理"), self.bgm_mode, None),
            (self.use_translator_ja, self.translator_ja_path, choose_tr_ja),
            (self.use_translator_general, self.translator_general_path, choose_tr_gen),
        ]
        for row, (left_w, mid_w, right_w) in enumerate(model_rows):
            models.addWidget(left_w, row, 0)
            models.addWidget(mid_w, row, 1)
            if right_w is not None:
                models.addWidget(right_w, row, 2)
        models.setColumnStretch(1, 1)
        models.setRowStretch(len(model_rows), 1)
        tabs.addTab(models_page, "模型")

        resources_page = QWidget()
        resources = QGridLayout(resources_page)
        self.translator_api_url = QLineEdit()
        self.translator_api_url.setPlaceholderText("留空使用本地 GGUF；或填 OpenAI 兼容 API（如 http://127.0.0.1:11434/v1）")
        self.translator_api_model = QLineEdit()
        self.translator_api_model.setPlaceholderText("API 模型名（仅填 API 地址时需要）")
        self.translator_api_key = QLineEdit()
        self.translator_api_key.setPlaceholderText("API Key（本地可留空）")
        self.translator_api_key.setEchoMode(QLineEdit.Password)
        api_row = QHBoxLayout()
        for field in (self.translator_api_url, self.translator_api_model, self.translator_api_key):
            ph_width = field.fontMetrics().horizontalAdvance(field.placeholderText()) + 22
            field.setMinimumWidth(ph_width)
            api_row.addWidget(field, ph_width)
        self.download_source = QComboBox()
        self.download_source.addItem("ModelScope 魔搭（国内高速）", "https://modelscope.cn")
        self.download_source.addItem("hf-mirror 镜像", "https://hf-mirror.com")
        self.download_source.addItem("Hugging Face 官方", "https://huggingface.co")
        self.download_profile = QComboBox()
        for key, spec in PROFILES.items():
            self.download_profile.addItem(spec["title"], key)
        self.proxy = QLineEdit()
        self.proxy.setPlaceholderText("可选下载代理；例 http://127.0.0.1:7897")
        self.download_button = QPushButton("下载所选模型")
        self.download_button.clicked.connect(self.start_download)
        self.resource_label = QLabel("模型按需加载；下载后离线识别，不上传视频。")
        self.resource_label.setWordWrap(True)
        clear = QPushButton("查看 / 清理裁切与音频缓存")
        clear.clicked.connect(self.clear_cache)
        resources.addWidget(QLabel("翻译 API（可选）"), 0, 0)
        resources.addLayout(api_row, 0, 1)
        for row, (title, widget) in enumerate([
            ("下载模型", self.download_profile),
            ("下载来源", self.download_source),
            ("HTTP 代理", self.proxy),
        ], start=1):
            resources.addWidget(QLabel(title), row, 0)
            resources.addWidget(widget, row, 1)
        resources.addWidget(self.download_button, 4, 1)
        resources.addWidget(self.resource_label, 5, 1)
        resources.addWidget(clear, 6, 1)
        resources.setColumnStretch(1, 1)
        resources.setRowStretch(7, 1)
        tabs.addTab(resources_page, "资源")

        self.tabs = tabs
        layout.addWidget(tabs, 2)
        self.footer_widget = QWidget()
        footer = QHBoxLayout(self.footer_widget)
        footer.setContentsMargins(0, 0, 0, 0)
        self.recognize_button = QPushButton("提取原声并翻译")
        self.recognize_button.setStyleSheet("background:#245cc5;color:white;padding:9px 24px;font-weight:600")
        self.recognize_button.clicked.connect(lambda: self._guard(self.start_recognition))
        self.retry_button = QPushButton("仅重跑选中片段")
        self.retry_button.clicked.connect(lambda: self._guard(lambda: self.start_recognition(True)))
        self.auto_translate = QCheckBox("提取后自动翻译")
        self.auto_translate.setChecked(True)
        self.auto_translate.setToolTip("默认流程：先按原声语言提取干净原文，再自动上下文翻译为中文")
        self.progress = QProgressBar()
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.cancel_button = QPushButton("取消任务")
        self.cancel_button.clicked.connect(self.cancel_task)
        footer.addWidget(self.recognize_button)
        footer.addWidget(self.retry_button)
        footer.addWidget(self.auto_translate)
        footer.addWidget(self.progress, 1)
        footer.addWidget(self.cancel_button)
        layout.addWidget(self.footer_widget)
        self.statusBar().showMessage("就绪")
        self.audio_track.currentIndexChanged.connect(self.player.set_track)
        QShortcut(QKeySequence("Ctrl+Space"), self, activated=self.player.toggle)
        QShortcut(QKeySequence("Ctrl+I"), self, activated=lambda: self.in_time.setText(format_time(self.player.player.position())))
        QShortcut(QKeySequence("Ctrl+O"), self, activated=lambda: self.out_time.setText(format_time(self.player.player.position())))

    def set_fullscreen_mode(self, mode: str):
        if mode not in ("normal", "window", "screen"):
            return
        if mode != "normal" and mode == self.fullscreen_mode:
            mode = "normal"
        if mode == "normal":
            if self.isFullScreen():
                if self._pre_fullscreen_maximized:
                    self.showMaximized()
                else:
                    self.showNormal()
            self.menuBar().setVisible(True)
            self.source_label.setVisible(True)
            self.clip_box.setVisible(True)
            self.tabs.setVisible(True)
            self.footer_widget.setVisible(True)
            self.statusBar().setVisible(True)
            self.main_layout.setContentsMargins(16, 12, 16, 12)
        elif mode == "window":
            if self.isFullScreen():
                if self._pre_fullscreen_maximized:
                    self.showMaximized()
                else:
                    self.showNormal()
            self.menuBar().setVisible(True)
            self.source_label.setVisible(False)
            self.clip_box.setVisible(False)
            self.tabs.setVisible(False)
            self.footer_widget.setVisible(False)
            self.statusBar().setVisible(False)
            self.main_layout.setContentsMargins(0, 0, 0, 0)
        elif mode == "screen":
            if self.fullscreen_mode == "normal":
                self._pre_fullscreen_maximized = self.isMaximized()
            self.menuBar().setVisible(False)
            self.source_label.setVisible(False)
            self.clip_box.setVisible(False)
            self.tabs.setVisible(False)
            self.footer_widget.setVisible(False)
            self.statusBar().setVisible(False)
            self.main_layout.setContentsMargins(0, 0, 0, 0)
            self.showFullScreen()
        self.fullscreen_mode = mode
        self.player.set_fullscreen_state(mode)

    def eventFilter(self, obj, event):
        if event.type() == QEvent.KeyPress and isinstance(obj, QWidget) and obj.window() is self:
            focus = QApplication.focusWidget()
            if isinstance(focus, (QLineEdit, QTextEdit, QPlainTextEdit, QAbstractSpinBox)):
                return super().eventFilter(obj, event)
            key = event.key()
            mods = event.modifiers()
            if key == Qt.Key_Escape and self.fullscreen_mode != "normal":
                self.set_fullscreen_mode("normal")
                return True
            if mods == Qt.NoModifier:
                if key in (Qt.Key_Left, Qt.Key_Comma):
                    self.player.step_frame(-1)
                    return True
                if key in (Qt.Key_Right, Qt.Key_Period):
                    self.player.step_frame(1)
                    return True
                if key == Qt.Key_Space:
                    self.player.toggle()
                    return True
                if key == Qt.Key_M:
                    self.player.mute_checkbox.toggle()
                    return True
                if key == Qt.Key_BracketLeft:
                    self.player.cycle_playback_rate(-1)
                    return True
                if key == Qt.Key_BracketRight:
                    self.player.cycle_playback_rate(1)
                    return True
                if key in (Qt.Key_F, Qt.Key_F11):
                    self.set_fullscreen_mode("screen")
                    return True
                if key == Qt.Key_W:
                    self.set_fullscreen_mode("window")
                    return True
                if key in (Qt.Key_Up, Qt.Key_Down) and not isinstance(focus, (QTableWidget, QComboBox)):
                    self.player.adjust_volume(5 if key == Qt.Key_Up else -5)
                    return True
            elif mods == Qt.ShiftModifier:
                if key == Qt.Key_Left:
                    self.player.seek_relative(-5000)
                    return True
                if key == Qt.Key_Right:
                    self.player.seek_relative(5000)
                    return True
            elif mods == Qt.AltModifier and key in (Qt.Key_Return, Qt.Key_Enter):
                self.set_fullscreen_mode("window")
                return True
        return super().eventFilter(obj, event)

    def _model_slots(self):
        return {
            "baseline": (self.model_path, "model_path"),
            "japanese": (self.japanese_model_path, "japanese_model_path"),
            "events": (self.event_model_path, "event_model_path"),
            "separator": (self.separator_model_path, "separator_model_path"),
            "translator_ja": (self.translator_ja_path, "translator_ja_path"),
            "translator_general": (self.translator_general_path, "translator_general_path"),
        }

    def _discover_models(self, root: Path) -> dict[str, list[str]]:
        roots = [root / "resources/models", self.data_root / "models"]
        found: dict[str, list[str]] = {k: [] for k in self._model_slots()}

        def add(slot: str, p: Path):
            s = str(p)
            if s not in found[slot]:
                found[slot].append(s)

        for name in ("whisper-large-v2", "whisper-large-v3-turbo", "whisper-large-v3", "whisper-small"):
            for base in roots:
                cand = base / name
                if (cand / "model.bin").is_file():
                    add("baseline", cand)
        for base in roots:
            if base.is_dir():
                for cand in sorted(base.iterdir()):
                    if cand.is_dir() and (cand / "model.bin").is_file() and not cand.name.lower().startswith("anime-whisper"):
                        add("baseline", cand)

        for name in ("anime-whisper-fp16", "anime-whisper-int8"):
            for base in roots:
                cand = base / name
                if (cand / "config.json").is_file():
                    add("japanese", cand)
        for base in roots:
            if base.is_dir():
                for cand in sorted(base.iterdir()):
                    if cand.is_dir() and cand.name.lower().startswith("anime-whisper") and (cand / "config.json").is_file():
                        add("japanese", cand)

        for base in roots:
            cand = base / "audio-events"
            if (cand / "config.json").is_file():
                add("events", cand)
            if base.is_dir():
                for sub in sorted(base.iterdir()):
                    if sub.is_dir() and (sub / "model_quantized.onnx").is_file() and (sub / "config.json").is_file():
                        add("events", sub)

        for name, marker in (("bandit-v2", "bandit-spectral.onnx"), ("bgm-separator", "mrx.int8.onnx")):
            for base in roots:
                cand = base / name
                if (cand / marker).is_file():
                    add("separator", cand)
        for base in roots:
            if base.is_dir():
                for sub in sorted(base.iterdir()):
                    if sub.is_dir() and ((sub / "bandit-spectral.onnx").is_file() or (sub / "mrx.int8.onnx").is_file()):
                        add("separator", sub)

        for base in roots:
            tr_dir = base / "translators"
            if tr_dir.is_dir():
                for gguf in sorted(tr_dir.glob("*.gguf")):
                    if "sakura" in gguf.name.lower():
                        add("translator_ja", gguf)
                    else:
                        add("translator_general", gguf)
        return found

    def _restore_preferences(self):
        path = self.data_root / "preferences.json"
        saved = {}
        if path.exists():
            try:
                saved = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(saved, dict) or any(not isinstance(saved.get(key, ""), str) for key in (
                        "model_path", "event_model_path", "japanese_model_path", "separator_model_path", "bgm_mode", "device",
                        "translator_ja_path", "translator_general_path", "translator_api_url", "translator_api_model", "translator_api_key")):
                    raise ValueError("无效的偏好设置")
            except (ValueError, OSError):
                saved = {}

        root = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parents[3]
        discovered = self._discover_models(root)
        saved_history = saved.get("model_history") if isinstance(saved.get("model_history"), dict) else {}
        saved_selected = saved.get("model_selected") if isinstance(saved.get("model_selected"), dict) else {}
        pruned = False

        # Populate valid history + discovered local models for every slot.
        for slot, (combo, pref_key) in self._model_slots().items():
            raw_hist = saved_history.get(slot, [])
            if isinstance(raw_hist, list):
                if combo.load_history(raw_hist):
                    pruned = True
            for p in discovered.get(slot, []):
                combo.add_path(p, select=False)

        # Restore active selection & enabled checkbox per slot (pruning missing paths).
        for slot, (combo, pref_key) in self._model_slots().items():
            is_optional = combo._checkbox is not None
            raw_active = saved.get(pref_key, "") if pref_key in saved else None
            raw_remembered = saved_selected.get(slot, "") if isinstance(saved_selected.get(slot, ""), str) else ""

            if not is_optional:
                if raw_active:
                    if combo._path_exists(raw_active):
                        combo.add_path(raw_active, select=True)
                    else:
                        pruned = True
                if not combo.selected_path() and combo.count() > 0:
                    combo.add_path(combo.itemData(0), select=True)
                continue

            if raw_active is not None:
                if raw_active == "":
                    # Explicitly disabled: keep unchecked, but pre-select remembered or first valid path in dropdown.
                    combo.setText("")
                    if raw_remembered and combo._path_exists(raw_remembered):
                        combo.add_path(raw_remembered, select=True, check=False)
                    elif raw_remembered:
                        pruned = True
                    if not combo.selected_path() and combo.count() > 0:
                        combo.add_path(combo.itemData(0), select=True, check=False)
                elif combo._path_exists(raw_active):
                    combo.add_path(raw_active, select=True, check=True)
                else:
                    # Saved active path no longer exists -> prune and leave disabled.
                    pruned = True
                    combo.setText("")
                    if combo.count() > 0:
                        combo.add_path(combo.itemData(0), select=True, check=False)
            else:
                # Key not present in saved preferences -> auto-enable if a local model was discovered.
                if combo.count() > 0:
                    combo.add_path(combo.itemData(0), select=True, check=True)
                else:
                    combo.setText("")

        self.translator_api_url.setText(saved.get("translator_api_url", ""))
        self.translator_api_model.setText(saved.get("translator_api_model", ""))
        self.translator_api_key.setText(saved.get("translator_api_key", ""))
        self.device.setCurrentIndex(max(0, self.device.findData(saved.get("device", "cpu"))))
        if "bgm_mode" in saved:
            self.bgm_mode.setCurrentIndex(max(0, self.bgm_mode.findData(saved.get("bgm_mode", "original"))))
        elif self.event_model_path.text():
            self.bgm_mode.setCurrentIndex(1)
        else:
            self.bgm_mode.setCurrentIndex(0)

        auto_tr = saved.get("auto_translate", True)
        self.auto_translate.setChecked(bool(auto_tr) if isinstance(auto_tr, bool) else True)
        self._sync_recognize_button_text()

        last_lang = saved.get("last_source_language", "")
        if isinstance(last_lang, str) and self.language.findData(last_lang) >= 0:
            self.language.setCurrentIndex(self.language.findData(last_lang))

        if pruned and path.exists():
            self._save_preferences()

    def _connect_preference_signals(self):
        self.device.currentIndexChanged.connect(lambda: self._save_preferences())
        self.bgm_mode.currentIndexChanged.connect(lambda: self._save_preferences())
        self.language.activated.connect(lambda: self._save_preferences())
        self.auto_translate.toggled.connect(self._on_auto_translate_toggled)
        self.model_path.changed.connect(lambda: self._save_preferences())
        self.japanese_model_path.changed.connect(lambda: self._save_preferences())
        self.event_model_path.changed.connect(self._on_event_slot_changed)
        self.separator_model_path.changed.connect(self._on_separator_slot_changed)
        self.translator_ja_path.changed.connect(lambda: self._save_preferences())
        self.translator_general_path.changed.connect(lambda: self._save_preferences())
        self.translator_api_url.editingFinished.connect(self._save_preferences)
        self.translator_api_model.editingFinished.connect(self._save_preferences)
        self.translator_api_key.editingFinished.connect(self._save_preferences)

    def _sync_recognize_button_text(self):
        self.recognize_button.setText("提取原声并翻译" if self.auto_translate.isChecked() else "仅提取原声字幕")

    def _on_auto_translate_toggled(self, checked: bool):
        self._sync_recognize_button_text()
        self._save_preferences()

    def _on_event_slot_changed(self):
        if not self.event_model_path.is_enabled_checked():
            if self.bgm_mode.currentData() in ("review", "conservative"):
                self.bgm_mode.blockSignals(True)
                self.bgm_mode.setCurrentIndex(0)
                self.bgm_mode.blockSignals(False)
        elif self.event_model_path.text() and self.bgm_mode.currentData() == "original":
            self.bgm_mode.blockSignals(True)
            self.bgm_mode.setCurrentIndex(1)
            self.bgm_mode.blockSignals(False)
        self._save_preferences()

    def _on_separator_slot_changed(self):
        if not self.separator_model_path.is_enabled_checked():
            if self.bgm_mode.currentData() == "separate":
                self.bgm_mode.blockSignals(True)
                self.bgm_mode.setCurrentIndex(1 if self.event_model_path.text() else 0)
                self.bgm_mode.blockSignals(False)
        elif self.separator_model_path.text():
            self.bgm_mode.blockSignals(True)
            self.bgm_mode.setCurrentIndex(max(0, self.bgm_mode.findData("separate")))
            self.bgm_mode.blockSignals(False)
        self._save_preferences()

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
        self.auto_translate.setEnabled(not busy)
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
        self._last_followed_cue_id = None
        self.player.set_fps(media.fps)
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
            detected_lang = _map_track_language(media.audio_tracks[0].language)
            if detected_lang and self.language.findData(detected_lang) >= 0:
                self.language.setCurrentIndex(self.language.findData(detected_lang))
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
        has_default_full = any(c.id == "full" and c.start_ms == 0 and c.end_ms == self.media.duration_ms for c in self.project.clips)
        existing = [c for c in self.project.clips if not (c.id == "full" and c.start_ms == 0 and c.end_ms == self.media.duration_ms)]
        if has_default_full and self.project.cues:
            if QMessageBox.question(self, "替换全片片段", "添加手动片段将替换默认全片及其字幕，是否继续？",
                                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
                return
            self.project.cues = [c for c in self.project.cues if c.clip_id != "full"]
        validate_clips(existing + [candidate], self.media.duration_ms)
        self.project.clips = sorted(existing + [candidate], key=lambda c: c.start_ms)
        self.refresh_clips()
        self.refresh_cues()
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
        self._update_overlay_subtitle(self.player.player.position())

    def _update_overlay_subtitle(self, ms: int):
        mode = self.overlay_mode.currentData() if hasattr(self, "overlay_mode") else "bilingual"
        active = []
        active_row = -1
        fallback_row = -1
        for idx, c in enumerate(self.project.cues):
            if not (c.start_ms <= ms < c.end_ms):
                continue
            if fallback_row < 0:
                fallback_row = idx
            if c.excluded:
                continue
            if active_row < 0:
                active_row = idx
            orig = c.text.strip()
            trans = c.translation.strip()
            if mode == "original":
                line = orig
            elif mode == "translation":
                line = trans or orig
            else:
                line = f"{trans}\n{orig}" if (trans and orig and trans != orig) else (trans or orig)
            if line:
                active.append(line)
        self.player.set_subtitle("\n".join(active))
        follow_row = active_row if active_row >= 0 else fallback_row
        if follow_row >= 0:
            cue_id = self.project.cues[follow_row].id
            changed = cue_id != self._last_followed_cue_id
            self._last_followed_cue_id = cue_id
            self.cue_table.set_active_row(follow_row, scroll=changed)
        else:
            self._last_followed_cue_id = None
            self.cue_table.set_active_row(-1, scroll=False)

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
            progress("正在用通用模型补识别选中句…")
            return recognize_clip(media, retry_clip, settings, self.cache, cancel)

        def accept(results):
            candidate = "\n".join(c.text for c in results if c.text.strip()).strip()
            if not candidate or not any(unicodedata.category(c)[0] in {"L", "N"} for c in candidate):
                self.statusBar().showMessage("未识别出有效备选文字，原结果已保留")
                return
            if candidate == cue.text:
                self.statusBar().showMessage("备选文字与原结果相同，未作修改")
                return
            if QMessageBox.question(self, "补识别备选",
                    f"原结果：{cue.text}\n\n备选文字：{candidate}\n\n是否采用这段文字？（时间和导出勾选不变）",
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
                self.statusBar().showMessage("未采用备选，原结果已保留")
                return
            original = cue.text
            cue.text_history.append({"before": original, "after": candidate})
            cue.text = candidate
            cue.review_reasons = [r for r in cue.review_reasons if not r.startswith("仅有标点或符号")]
            cue.review_reasons.append(f"已采用补识别备选（原结果：{original}）")
            self.refresh_cues()
            self.mark_dirty()
            self.statusBar().showMessage("已采用补识别备选（悬停原文可查看历史）")

        self._start_task(operation, accept)

    def add_cue(self):
        clip = self.selected_clip()
        start = max(clip.start_ms, min(self.player.player.position(), clip.end_ms - 1))
        new_id = uuid4().hex
        self.project.cues.append(Cue(new_id, clip.id, start, min(start + 1000, clip.end_ms), "", ["手动补录发声文字"]))
        self.refresh_cues()
        row = next((i for i, c in enumerate(self.project.cues) if c.id == new_id), -1)
        if row >= 0:
            self.cue_table.selectRow(row)
            self.cue_table.setCurrentCell(row, 2)
            item = self.cue_table.item(row, 2)
            if item is not None:
                self.cue_table.scrollToItem(item, QAbstractItemView.PositionAtCenter)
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
                        japanese_model_path=self.japanese_model_path.text().strip(),
                        separator_model_path=self.separator_model_path.text().strip(),
                        translator_ja_path=self.translator_ja_path.text().strip(),
                        translator_general_path=self.translator_general_path.text().strip(),
                        translator_api_url=self.translator_api_url.text().strip(),
                        translator_api_key=self.translator_api_key.text().strip(),
                        translator_api_model=self.translator_api_model.text().strip())

    def _save_preferences(self):
        slots = self._model_slots()
        payload = {
            "model_path": self.model_path.text().strip(),
            "device": self.device.currentData(),
            "event_model_path": self.event_model_path.text().strip(),
            "bgm_mode": self.bgm_mode.currentData(),
            "japanese_model_path": self.japanese_model_path.text().strip(),
            "separator_model_path": self.separator_model_path.text().strip(),
            "translator_ja_path": self.translator_ja_path.text().strip(),
            "translator_general_path": self.translator_general_path.text().strip(),
            "translator_api_url": self.translator_api_url.text().strip(),
            "translator_api_key": self.translator_api_key.text().strip(),
            "translator_api_model": self.translator_api_model.text().strip(),
            "auto_translate": self.auto_translate.isChecked(),
            "last_source_language": self.language.currentData(),
            "model_history": {slot: combo.history() for slot, (combo, _) in slots.items()},
            "model_selected": {slot: combo.selected_path() for slot, (combo, _) in slots.items()},
        }
        atomic_write(self.data_root / "preferences.json", json.dumps(payload, ensure_ascii=False, indent=2))

    def start_translation(self):
        if not self.media or not self.project.cues:
            raise ValueError("请先生成或导入字幕再执行翻译")
        settings = self._settings()
        self.project.settings = settings
        self._save_preferences()
        clips = [replace(c) for c in self.project.clips]
        cues = [replace(c) for c in self.project.cues]
        cue_by_id = {c.id: c for c in self.project.cues}
        translated_count = [0]

        def operation(cancel, progress):
            for batch in translate_cues(clips, cues, settings, cancel, progress):
                yield batch

        def accept(batch):
            for cue_id, text in batch:
                if cue_id in cue_by_id:
                    cue_by_id[cue_id].translation = text
                    translated_count[0] += 1
            self.refresh_cues()
            self.mark_dirty()

        self._start_task(operation, lambda _: self.statusBar().showMessage(f"上下文翻译完成 · 共更新 {translated_count[0]} 条译文"), accept)

    def start_recognition(self, selected_only=False):
        selected = self.selected_clip()
        pending = self._clip_from_controls(selected.id)
        if pending != selected:
            if len(self.project.clips) == 1 and selected.id == "full" and not self.project.cues:
                validate_clips([pending], self.media.duration_ms)
                self.project.clips = [pending]
                self.refresh_clips()
            elif QMessageBox.question(self, "应用片段修改", "当前片段设置已修改，是否先应用更改再开始识别？",
                                      QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes) == QMessageBox.Yes:
                self.update_clip()
            else:
                return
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
        auto_translate = self.auto_translate.isChecked()
        has_translator = bool(
            settings.translator_api_url.strip()
            or settings.translator_ja_path.strip()
            or settings.translator_general_path.strip()
        )
        translated_count = [0]
        translation_skipped_no_model = [False]

        def operation(cancel, progress):
            recognized_cues: list[Cue] = []
            for i, clip in enumerate(clips, 1):
                progress(f"识别原声 {i}/{len(clips)} · {LANGUAGES[clip.language]} · {settings.device}")
                cues = recognize_clip(media, clip, settings, self.cache, cancel)
                recognized_cues.extend(cues)
                yield ("cues", clip.id, cues)
            if auto_translate:
                clip_lang = {c.id: c.language for c in clips}
                need_translate = any(
                    not c.excluded and c.text.strip() and clip_lang.get(c.clip_id, "en") != "zh"
                    for c in recognized_cues
                )
                if need_translate:
                    if has_translator:
                        for batch in translate_cues(clips, recognized_cues, settings, cancel, progress):
                            yield ("translations", batch)
                    else:
                        translation_skipped_no_model[0] = True

        def accept(item):
            if item[0] == "cues":
                _, clip_id, cues = item
                self.project.cues = [c for c in self.project.cues if c.clip_id != clip_id] + cues
            elif item[0] == "translations":
                _, batch = item
                cue_by_id = {c.id: c for c in self.project.cues}
                for cue_id, text in batch:
                    if cue_id in cue_by_id:
                        cue_by_id[cue_id].translation = text
                        translated_count[0] += 1
            self.refresh_cues()
            self.mark_dirty()

        def done(_):
            total = len(self.project.cues)
            review_count = sum(1 for c in self.project.cues if c.review_reasons and not c.excluded)
            if total == 0:
                self.statusBar().showMessage("识别完成 · 未检测到语音或发声")
                return
            parts = [f"共 {total} 条字幕"]
            if translated_count[0]:
                parts.append(f"已上下文翻译 {translated_count[0]} 条")
            elif translation_skipped_no_model[0]:
                parts.append("未启用翻译模型，已跳过自动翻译")
            if review_count:
                parts.append(f"{review_count} 条建议核对")
            prefix = "提取并翻译完成" if translated_count[0] else "识别完成"
            self.statusBar().showMessage(f"{prefix} · " + "，".join(parts))

        self._start_task(operation, done, accept)

    def choose_model(self):
        path = QFileDialog.getExistingDirectory(self, "选择 CTranslate2 Whisper 模型目录")
        if path:
            self._guard(lambda: self._accept_model(path))

    def _accept_model(self, path):
        info = inspect_model(Path(path))
        self.model_path.setText(info["path"])
        self.resource_label.setText(f"多语言模型已就绪 · {info['bytes'] / 1048576:.1f} MiB")
        self._save_preferences()

    def choose_event_model(self):
        path = QFileDialog.getExistingDirectory(self, "选择声音辅助模型目录")
        if path:
            self._guard(lambda: self._accept_event_model(path))

    def _accept_event_model(self, path):
        info = inspect_event_model(Path(path))
        self.event_model_path.setText(info["path"])
        self.bgm_mode.setCurrentIndex(1)
        self.resource_label.setText("声音辅助模型已就绪")
        self._save_preferences()

    def clear_event_model(self):
        self.event_model_path.clear()
        self.bgm_mode.setCurrentIndex(0)
        self.resource_label.setText("已关闭声音辅助分析")
        self._save_preferences()

    def choose_japanese_model(self):
        path = QFileDialog.getExistingDirectory(self, "选择可选日语发声模型目录")
        if path:
            self._guard(lambda: self._accept_japanese_model(path))

    def _accept_japanese_model(self, path):
        info = inspect_model(Path(path))
        self.japanese_model_path.setText(info["path"])
        self.resource_label.setText("日语发声模型已就绪（仅用于日语片段）")
        self._save_preferences()

    def clear_japanese_model(self):
        self.japanese_model_path.clear()
        self.resource_label.setText("已关闭日语专用模型（改用多语言基线）")
        self._save_preferences()

    def choose_separator_model(self):
        path = QFileDialog.getExistingDirectory(self, "选择去 BGM 分离模型目录")
        if path:
            self._guard(lambda: self._accept_separator_model(path))

    def _accept_separator_model(self, path):
        info = inspect_separator_model(Path(path))
        self.separator_model_path.setText(info["path"])
        self.bgm_mode.setCurrentIndex(max(0, self.bgm_mode.findData("separate")))
        self.resource_label.setText(f"去 BGM 分离模型已就绪 · {info['bytes'] / 1048576:.1f} MiB")
        self._save_preferences()

    def clear_separator_model(self):
        self.separator_model_path.clear()
        if self.bgm_mode.currentData() == "separate":
            self.bgm_mode.setCurrentIndex(1 if self.event_model_path.text().strip() else 0)
        self.resource_label.setText("已关闭去 BGM 分离模型")
        self._save_preferences()

    def choose_translator_ja(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择日语翻译 GGUF 模型", "", "GGUF 模型 (*.gguf);;全部文件 (*)")
        if path:
            self.translator_ja_path.setText(path)
            self.resource_label.setText(f"日语翻译模型已就绪 · {Path(path).name}")
            self._save_preferences()

    def clear_translator_ja(self):
        self.translator_ja_path.clear()
        self.resource_label.setText("已关闭日语专用翻译模型")
        self._save_preferences()

    def choose_translator_general(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择通用翻译 GGUF 模型", "", "GGUF 模型 (*.gguf);;全部文件 (*)")
        if path:
            self.translator_general_path.setText(path)
            self.resource_label.setText(f"通用翻译模型已就绪 · {Path(path).name}")
            self._save_preferences()

    def clear_translator_general(self):
        self.translator_general_path.clear()
        self.resource_label.setText("已关闭通用翻译模型")
        self._save_preferences()

    def start_download(self):
        profile = self.download_profile.currentData()
        spec = PROFILES[profile]
        parent = QFileDialog.getExistingDirectory(self, f"选择模型存放位置（将新建 {spec['folder']} 子目录）", str(self.data_root))
        if not parent:
            return
        endpoint, proxy = self.download_source.currentData(), self.proxy.text().strip()
        target = Path(parent) / spec["folder"]
        callback = (self._accept_event_model if spec.get("kind") == "events"
                    else self._accept_separator_model if spec.get("kind") == "separator"
                    else self._accept_japanese_model if profile in ("anime-int8", "anime-fp16")
                    else self._accept_model)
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
        clip_cues = [c for c in self.project.cues if c.clip_id == clip.id]
        srt_mode = self.overlay_mode.currentData() if (hasattr(self, "overlay_mode") and any(c.translation.strip() for c in clip_cues)) else "original"
        srt = render_srt(clip_cues, clip.start_ms, clip.end_ms, mode=srt_mode)
        def operation(cancel, progress):
            progress("正在精确裁切并重新编码；原视频保持不变")
            result = export_clip(media, clip, target, cancel)
            if not cached:
                atomic_write(target.with_suffix(".srt"), srt)
            return result
        self._start_task(operation, lambda result: self.statusBar().showMessage(f"{'已缓存' if cached else '已另存（字幕从零开始）'}：{result}"))

    def export_srt_dialog(self, mode: str = "original"):
        if not self.media:
            return
        labels = {"original": ("导出原视频时间轴 SRT", ".srt"),
                  "translation": ("导出原视频时间轴译文 SRT", ".zh.srt"),
                  "bilingual": ("导出原视频时间轴双语 SRT", ".bilingual.srt")}
        title, suffix = labels.get(mode, labels["original"])
        name, _ = QFileDialog.getSaveFileName(self, title, self.media.path.stem + suffix, "SubRip (*.srt)")
        if name:
            def write():
                target = Path(name)
                if target.resolve() == self.media.path.resolve():
                    raise ValueError("字幕不能覆盖原视频")
                atomic_write(target, render_srt(self.project.cues, end_ms=self.media.duration_ms, mode=mode))
                self.statusBar().showMessage(f"已导出：{target}")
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
                self.separator_model_path.setText(project.settings.separator_model_path)
                self.translator_ja_path.setText(project.settings.translator_ja_path)
                self.translator_general_path.setText(project.settings.translator_general_path)
                self.translator_api_url.setText(project.settings.translator_api_url)
                self.translator_api_model.setText(project.settings.translator_api_model)
                self.translator_api_key.setText(project.settings.translator_api_key)
                self.bgm_mode.setCurrentIndex(max(0, self.bgm_mode.findData(project.settings.bgm_mode)))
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
        app = QApplication.instance()
        if app is not None:
            app.removeEventFilter(self)
        self.player.player.stop()
        event.accept()
