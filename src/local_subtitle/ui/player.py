from __future__ import annotations
from PySide6.QtCore import Qt, QPointF, QRect, QRectF, QSize, QUrl, Signal
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer, QVideoSink
from PySide6.QtGui import QAction, QActionGroup, QColor, QFont, QIcon, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import (
    QCheckBox, QHBoxLayout, QLabel, QMenu, QSlider, QToolButton, QVBoxLayout, QWidget,
)
from ..timeline import format_time


PLAYBACK_RATES: tuple[float, ...] = (0.25, 0.5, 1.0, 1.5, 2.0)


def _format_rate(rate: float) -> str:
    return f"{rate:g}x"


def _make_icon(kind: str, color: str = "#1f2937") -> QIcon:
    """Draw crisp 2x-DPI vector playback icons without external asset dependencies."""
    size = 24
    dpr = 2
    pm = QPixmap(size * dpr, size * dpr)
    pm.setDevicePixelRatio(dpr)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing, True)
    fg = QColor(color)
    pen = QPen(fg, 2.0, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)

    if kind == "play":
        p.setPen(Qt.NoPen)
        p.setBrush(fg)
        p.drawPolygon(QPolygonF([QPointF(7.5, 5.0), QPointF(19.0, 12.0), QPointF(7.5, 19.0)]))
    elif kind == "pause":
        p.setPen(Qt.NoPen)
        p.setBrush(fg)
        p.drawRoundedRect(QRectF(6.5, 5.0, 4.0, 14.0), 1.2, 1.2)
        p.drawRoundedRect(QRectF(13.5, 5.0, 4.0, 14.0), 1.2, 1.2)
    elif kind == "prev_frame":
        p.setPen(Qt.NoPen)
        p.setBrush(fg)
        p.drawRoundedRect(QRectF(5.5, 5.5, 2.4, 13.0), 0.9, 0.9)
        p.drawPolygon(QPolygonF([QPointF(18.0, 5.5), QPointF(9.2, 12.0), QPointF(18.0, 18.5)]))
    elif kind == "next_frame":
        p.setPen(Qt.NoPen)
        p.setBrush(fg)
        p.drawPolygon(QPolygonF([QPointF(6.0, 5.5), QPointF(14.8, 12.0), QPointF(6.0, 18.5)]))
        p.drawRoundedRect(QRectF(16.1, 5.5, 2.4, 13.0), 0.9, 0.9)
    elif kind == "speed":
        p.setPen(Qt.NoPen)
        p.setBrush(fg)
        p.drawPolygon(QPolygonF([QPointF(4.0, 6.0), QPointF(12.0, 12.0), QPointF(4.0, 18.0)]))
        p.drawPolygon(QPolygonF([QPointF(12.5, 6.0), QPointF(20.5, 12.0), QPointF(12.5, 18.0)]))
    elif kind == "volume":
        p.setPen(Qt.NoPen)
        p.setBrush(fg)
        p.drawPolygon(QPolygonF([
            QPointF(4.0, 9.5), QPointF(8.0, 9.5), QPointF(12.8, 5.5),
            QPointF(12.8, 18.5), QPointF(8.0, 14.5), QPointF(4.0, 14.5),
        ]))
        p.setPen(pen)
        p.setBrush(Qt.NoBrush)
        p.drawArc(QRectF(12.5, 8.2, 4.2, 7.6), -50 * 16, 100 * 16)
        p.drawArc(QRectF(14.5, 5.5, 6.0, 13.0), -52 * 16, 104 * 16)
    elif kind == "muted":
        p.setPen(Qt.NoPen)
        p.setBrush(fg)
        p.drawPolygon(QPolygonF([
            QPointF(4.0, 9.5), QPointF(8.0, 9.5), QPointF(12.8, 5.5),
            QPointF(12.8, 18.5), QPointF(8.0, 14.5), QPointF(4.0, 14.5),
        ]))
        p.setPen(QPen(QColor("#b91c1c"), 2.0, Qt.SolidLine, Qt.RoundCap))
        p.drawLine(QPointF(15.2, 9.2), QPointF(20.2, 14.8))
        p.drawLine(QPointF(20.2, 9.2), QPointF(15.2, 14.8))
    elif kind == "fullscreen":
        p.setPen(pen)
        p.setBrush(Qt.NoBrush)
        for (x1, y1, x2, y2, x3, y3) in (
            (5.0, 9.5, 5.0, 5.0, 9.5, 5.0),
            (14.5, 5.0, 19.0, 5.0, 19.0, 9.5),
            (19.0, 14.5, 19.0, 19.0, 14.5, 19.0),
            (9.5, 19.0, 5.0, 19.0, 5.0, 14.5),
        ):
            p.drawPolyline(QPolygonF([QPointF(x1, y1), QPointF(x2, y2), QPointF(x3, y3)]))
    elif kind == "exit_fullscreen":
        p.setPen(pen)
        p.setBrush(Qt.NoBrush)
        for (x1, y1, x2, y2, x3, y3) in (
            (9.5, 5.0, 9.5, 9.5, 5.0, 9.5),
            (14.5, 5.0, 14.5, 9.5, 19.0, 9.5),
            (14.5, 19.0, 14.5, 14.5, 19.0, 14.5),
            (9.5, 19.0, 9.5, 14.5, 5.0, 14.5),
        ):
            p.drawPolyline(QPolygonF([QPointF(x1, y1), QPointF(x2, y2), QPointF(x3, y3)]))

    p.end()
    return QIcon(pm)


class VideoCanvas(QWidget):
    """Paint decoded frames in Qt with optional live subtitle overlay."""
    def __init__(self):
        super().__init__()
        self.frame_image = None
        self.subtitle_text = ""
        self.sink = QVideoSink(self)
        self.sink.videoFrameChanged.connect(self._frame)

    def set_subtitle(self, text: str):
        if text != self.subtitle_text:
            self.subtitle_text = text
            self.update()

    def _frame(self, frame):
        if frame.isValid():
            image = frame.toImage()
            if not image.isNull():
                self.frame_image = image
                self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.fillRect(self.rect(), QColor("#111827"))
        if self.frame_image is not None:
            image = self.frame_image.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
            painter.drawImage((self.width() - image.width()) // 2, (self.height() - image.height()) // 2, image)
        else:
            painter.setPen(QColor("#aeb8c8"))
            painter.drawText(self.rect(), Qt.AlignCenter, "LocalSubtitle\n导入视频开始预览")
        if self.subtitle_text:
            font = QFont(self.font())
            font.setPointSize(max(11, min(16, self.height() // 22)))
            font.setBold(True)
            painter.setFont(font)
            margin_x = max(16, self.width() // 12)
            max_rect = QRect(margin_x, 0, max(60, self.width() - 2 * margin_x), self.height() // 2)
            bounds = painter.boundingRect(max_rect, Qt.AlignHCenter | Qt.TextWordWrap, self.subtitle_text)
            pad_x, pad_y = 14, 6
            box_w = min(self.width() - 16, bounds.width() + 2 * pad_x)
            box_h = bounds.height() + 2 * pad_y
            box = QRect((self.width() - box_w) // 2, max(8, self.height() - box_h - 14), box_w, box_h)
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(0, 0, 0, 185))
            painter.drawRoundedRect(box, 6, 6)
            painter.setPen(QColor("#ffffff"))
            painter.drawText(box.adjusted(pad_x, pad_y, -pad_x, -pad_y), Qt.AlignCenter | Qt.TextWordWrap, self.subtitle_text)


class Player(QWidget):
    failed = Signal(str)
    position_changed = Signal(int)
    fullscreen_requested = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._icon_play = _make_icon("play")
        self._icon_pause = _make_icon("pause")
        self._icon_prev_frame = _make_icon("prev_frame")
        self._icon_next_frame = _make_icon("next_frame")
        self._icon_speed = _make_icon("speed")
        self._icon_volume = _make_icon("volume")
        self._icon_muted = _make_icon("muted")
        self._icon_fullscreen = _make_icon("fullscreen")
        self._icon_exit_fullscreen = _make_icon("exit_fullscreen")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.video = VideoCanvas()
        self.video.setMinimumSize(400, 240)
        layout.addWidget(self.video, 1)

        controls = QHBoxLayout()
        controls.setContentsMargins(4, 2, 4, 2)
        controls.setSpacing(4)
        icon_size = QSize(18, 18)

        self.play_button = QToolButton()
        self.play_button.setIcon(self._icon_play)
        self.play_button.setIconSize(icon_size)
        self.play_button.setAutoRaise(True)
        self.play_button.setToolTip("播放 / 暂停（快捷键：Space / Ctrl+Space）")

        self.prev_frame_button = QToolButton()
        self.prev_frame_button.setIcon(self._icon_prev_frame)
        self.prev_frame_button.setIconSize(icon_size)
        self.prev_frame_button.setAutoRaise(True)
        self.prev_frame_button.setToolTip("上一帧（快捷键：← 或 , ；Shift+← 快退 5 秒）")

        self.next_frame_button = QToolButton()
        self.next_frame_button.setIcon(self._icon_next_frame)
        self.next_frame_button.setIconSize(icon_size)
        self.next_frame_button.setAutoRaise(True)
        self.next_frame_button.setToolTip("下一帧（快捷键：→ 或 . ；Shift+→ 快进 5 秒）")

        self.slider = QSlider(Qt.Horizontal)
        self.clock = QLabel("00:00:00.000 / 00:00:00.000")

        self.rate_button = QToolButton()
        self.rate_button.setIcon(self._icon_speed)
        self.rate_button.setIconSize(QSize(15, 15))
        self.rate_button.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.rate_button.setPopupMode(QToolButton.InstantPopup)
        self.rate_button.setAutoRaise(True)
        self.rate_button.setText("1x")
        self.rate_button.setToolTip("播放倍速（点击展开选择；快捷键：[ 减速 / ] 加速）")
        self.rate_menu = QMenu(self)
        self._rate_group = QActionGroup(self)
        self._rate_group.setExclusive(True)
        self.rate_actions: dict[float, QAction] = {}
        for rate in PLAYBACK_RATES:
            act = QAction(_format_rate(rate), self)
            act.setCheckable(True)
            act.setChecked(rate == 1.0)
            act.triggered.connect(lambda checked=False, r=rate: self.set_playback_rate(r))
            self._rate_group.addAction(act)
            self.rate_menu.addAction(act)
            self.rate_actions[rate] = act
        self.rate_button.setMenu(self.rate_menu)

        self.mute_checkbox = QCheckBox("")
        self.mute_checkbox.setIcon(self._icon_volume)
        self.mute_checkbox.setIconSize(QSize(16, 16))
        self.mute_checkbox.setToolTip("静音（快捷键：M）")

        self.volume_slider = QSlider(Qt.Horizontal)
        self.volume_slider.setRange(0, 100)
        self.volume_slider.setValue(70)
        self.volume_slider.setFixedWidth(68)
        self.volume_slider.setToolTip("音量调节（快捷键：↑ / ↓）")
        self.volume_label = QLabel("70%")
        self.volume_label.setFixedWidth(32)

        self.fullscreen_button = QToolButton()
        self.fullscreen_button.setIcon(self._icon_fullscreen)
        self.fullscreen_button.setIconSize(icon_size)
        self.fullscreen_button.setPopupMode(QToolButton.InstantPopup)
        self.fullscreen_button.setAutoRaise(True)
        self.fullscreen_button.setToolTip("全屏播放（点击选择程序内全屏 Alt+Enter 或显示器全屏 F / F11，Esc 退出）")
        self.fullscreen_menu = QMenu(self)
        self.action_window_fullscreen = QAction("程序内全屏 (W / Alt+Enter)", self)
        self.action_window_fullscreen.setCheckable(True)
        self.action_window_fullscreen.triggered.connect(lambda: self.fullscreen_requested.emit("window"))
        self.action_screen_fullscreen = QAction("显示器全屏 (F / F11)", self)
        self.action_screen_fullscreen.setCheckable(True)
        self.action_screen_fullscreen.triggered.connect(lambda: self.fullscreen_requested.emit("screen"))
        self.action_exit_fullscreen = QAction("退出全屏 (Esc)", self)
        self.action_exit_fullscreen.setEnabled(False)
        self.action_exit_fullscreen.triggered.connect(lambda: self.fullscreen_requested.emit("normal"))
        self.fullscreen_menu.addAction(self.action_window_fullscreen)
        self.fullscreen_menu.addAction(self.action_screen_fullscreen)
        self.fullscreen_menu.addSeparator()
        self.fullscreen_menu.addAction(self.action_exit_fullscreen)
        self.fullscreen_button.setMenu(self.fullscreen_menu)

        controls.addWidget(self.play_button)
        controls.addWidget(self.prev_frame_button)
        controls.addWidget(self.next_frame_button)
        controls.addWidget(self.slider, 1)
        controls.addWidget(self.clock)
        controls.addWidget(self.rate_button)
        controls.addWidget(self.mute_checkbox)
        controls.addWidget(self.volume_slider)
        controls.addWidget(self.volume_label)
        controls.addWidget(self.fullscreen_button)
        layout.addLayout(controls)

        self.player = QMediaPlayer(self)
        self.audio = QAudioOutput(self)
        self.player.setAudioOutput(self.audio)
        self.player.setVideoSink(self.video.sink)
        self.audio.setVolume(0.7)
        self.stop_ms = None
        self.track_ordinal = 0
        self.frame_ms = 33
        self._playback_rate = 1.0

        self.mute_checkbox.toggled.connect(self._on_muted_changed)
        self.volume_slider.valueChanged.connect(self._set_volume)
        self.player.positionChanged.connect(self._position)
        self.player.durationChanged.connect(lambda ms: self.slider.setRange(0, ms))
        self.player.playbackStateChanged.connect(self._on_state_changed)
        self.slider.sliderReleased.connect(lambda: self.seek(self.slider.value()))
        self.play_button.clicked.connect(self.toggle)
        self.prev_frame_button.clicked.connect(lambda: self.step_frame(-1))
        self.next_frame_button.clicked.connect(lambda: self.step_frame(1))
        self.player.mediaStatusChanged.connect(self._status)
        self.player.errorOccurred.connect(lambda error, message: self.failed.emit(message))

    def load(self, path):
        self.stop_ms = None
        self.video.frame_image = None
        self.video.set_subtitle("")
        self.video.update()
        self.player.setSource(QUrl.fromLocalFile(str(path)))
        self.player.setPlaybackRate(self._playback_rate)

    def set_fps(self, fps: float):
        self.frame_ms = max(1, round(1000.0 / fps)) if fps and fps > 0 else 33

    def set_subtitle(self, text: str):
        self.video.set_subtitle(text)

    def playback_rate(self) -> float:
        return self._playback_rate

    def set_playback_rate(self, rate: float):
        closest = min(PLAYBACK_RATES, key=lambda r: abs(r - rate))
        self._playback_rate = closest
        self.player.setPlaybackRate(closest)
        self.rate_button.setText(_format_rate(closest))
        act = self.rate_actions.get(closest)
        if act is not None:
            act.setChecked(True)

    def cycle_playback_rate(self, delta: int):
        idx = PLAYBACK_RATES.index(self._playback_rate) if self._playback_rate in PLAYBACK_RATES else 2
        nxt = max(0, min(len(PLAYBACK_RATES) - 1, idx + delta))
        self.set_playback_rate(PLAYBACK_RATES[nxt])

    def set_fullscreen_state(self, mode: str):
        in_fs = mode in ("window", "screen")
        self.fullscreen_button.setIcon(self._icon_exit_fullscreen if in_fs else self._icon_fullscreen)
        self.action_window_fullscreen.setChecked(mode == "window")
        self.action_screen_fullscreen.setChecked(mode == "screen")
        self.action_exit_fullscreen.setEnabled(in_fs)

    def _on_state_changed(self, state):
        self.play_button.setIcon(self._icon_pause if state == QMediaPlayer.PlayingState else self._icon_play)

    def _on_muted_changed(self, muted: bool):
        self.audio.setMuted(muted)
        self.mute_checkbox.setIcon(self._icon_muted if muted else self._icon_volume)

    def _set_volume(self, value: int):
        self.audio.setVolume(max(0.0, min(1.0, value / 100.0)))
        self.volume_label.setText(f"{value}%")
        if value > 0 and self.mute_checkbox.isChecked():
            self.mute_checkbox.setChecked(False)

    def adjust_volume(self, delta: int):
        self.volume_slider.setValue(max(0, min(100, self.volume_slider.value() + delta)))

    def _status(self, status):
        if status == QMediaPlayer.LoadedMedia:
            self.player.setActiveAudioTrack(self.track_ordinal)
            self.player.setPlaybackRate(self._playback_rate)

    def set_track(self, ordinal):
        self.track_ordinal = ordinal
        self.player.setActiveAudioTrack(ordinal)

    def seek(self, ms):
        self.stop_ms = None
        duration = self.player.duration()
        clamped = max(0, min(duration, ms)) if duration > 0 else max(0, ms)
        self.player.setPosition(clamped)

    def seek_relative(self, delta_ms: int):
        self.seek(self.player.position() + delta_ms)

    def step_frame(self, delta: int):
        self.stop_ms = None
        if self.player.playbackState() == QMediaPlayer.PlayingState:
            self.player.pause()
        self.seek(self.player.position() + delta * self.frame_ms)

    def play_range(self, start, end):
        self.player.setPosition(start)
        self.stop_ms = end
        self.player.play()

    def toggle(self):
        self.stop_ms = None
        if self.player.playbackState() == QMediaPlayer.PlayingState:
            self.player.pause()
        else:
            self.player.play()

    def _position(self, ms):
        if not self.slider.isSliderDown():
            self.slider.setValue(ms)
        self.clock.setText(f"{format_time(ms)} / {format_time(self.player.duration())}")
        self.position_changed.emit(ms)
        if self.stop_ms is not None and ms >= self.stop_ms:
            self.player.pause()
            self.stop_ms = None
