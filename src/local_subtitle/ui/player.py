from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer, QVideoSink
from PySide6.QtGui import QPainter, QColor
from PySide6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QSlider, QLabel
from ..timeline import format_time


class VideoCanvas(QWidget):
    """Paint decoded frames in Qt, avoiding platform-native overlay surfaces."""
    def __init__(self):
        super().__init__()
        self.frame_image = None
        self.sink = QVideoSink(self)
        self.sink.videoFrameChanged.connect(self._frame)

    def _frame(self, frame):
        if frame.isValid():
            image = frame.toImage()
            if not image.isNull():
                self.frame_image = image
                self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#111827"))
        if self.frame_image is not None:
            image = self.frame_image.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
            painter.drawImage((self.width() - image.width()) // 2, (self.height() - image.height()) // 2, image)
        else:
            painter.setPen(QColor("#aeb8c8"))
            painter.drawText(self.rect(), Qt.AlignCenter, "LocalSubtitle\n导入视频开始预览")


class Player(QWidget):
    failed = Signal(str)
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.video = VideoCanvas()
        self.video.setMinimumSize(400, 240)
        layout.addWidget(self.video, 1)
        controls = QHBoxLayout()
        self.play_button = QPushButton("播放 / 暂停")
        self.slider = QSlider(Qt.Horizontal)
        self.clock = QLabel("00:00:00.000 / 00:00:00.000")
        controls.addWidget(self.play_button)
        controls.addWidget(self.slider, 1)
        controls.addWidget(self.clock)
        layout.addLayout(controls)
        self.player = QMediaPlayer(self)
        self.audio = QAudioOutput(self)
        self.player.setAudioOutput(self.audio)
        self.player.setVideoSink(self.video.sink)
        self.audio.setVolume(0.7)
        self.stop_ms = None
        self.track_ordinal = 0
        self.player.positionChanged.connect(self._position)
        self.player.durationChanged.connect(lambda ms: self.slider.setRange(0, ms))
        self.slider.sliderReleased.connect(lambda: self.seek(self.slider.value()))
        self.play_button.clicked.connect(self.toggle)
        self.player.mediaStatusChanged.connect(self._status)
        self.player.errorOccurred.connect(lambda error, message: self.failed.emit(message))

    def load(self, path):
        self.stop_ms = None
        self.video.frame_image = None
        self.video.update()
        self.player.setSource(QUrl.fromLocalFile(str(path)))

    def _status(self, status):
        if status == QMediaPlayer.LoadedMedia:
            self.player.setActiveAudioTrack(self.track_ordinal)

    def set_track(self, ordinal):
        self.track_ordinal = ordinal
        self.player.setActiveAudioTrack(ordinal)

    def seek(self, ms):
        self.stop_ms = None
        self.player.setPosition(ms)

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
        if self.stop_ms is not None and ms >= self.stop_ms:
            self.player.pause()
            self.stop_ms = None
