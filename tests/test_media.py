"""Real decoder tests catch offset loss and wrong audio-track selection."""
import subprocess
import threading
import wave
from pathlib import Path
import pytest

BIN = Path(__file__).parents[1] / "resources/ffmpeg/ffmpeg-master-latest-win64-lgpl-shared/bin"


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    path = tmp_path_factory.mktemp("媒体 空格") / "多音轨 视频.mkv"
    subprocess.run([str(BIN / "ffmpeg.exe"), "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=25:duration=4",
                    "-itsoffset", "1", "-f", "lavfi", "-i", "sine=frequency=440:duration=3",
                    "-f", "lavfi", "-i", "sine=frequency=880:duration=4", "-map", "0:v", "-map", "1:a", "-map", "2:a",
                    "-c:v", "mpeg4", "-c:a", "pcm_s16le", "-metadata:s:a:0", "language=jpn", str(path)], check=True)
    return path


def test_probe_and_audio_delay_preserved(source, tmp_path):
    from local_subtitle.media import probe, extract_audio
    from local_subtitle.domain import Clip
    import numpy as np
    info = probe(source)
    assert info.duration_ms == 4000
    assert len(info.audio_tracks) == 2
    assert info.audio_tracks[0].language == "jpn"
    audio = extract_audio(info, Clip("a", 0, 2000, "ja", info.audio_tracks[0].index), tmp_path / "a.wav", threading.Event())
    with wave.open(str(audio)) as stream:
        samples = np.frombuffer(stream.readframes(stream.getnframes()), dtype=np.int16)
        assert stream.getframerate() == 16000
    assert len(samples) == 32000
    assert abs(samples[:14000]).max() == 0
    assert abs(samples[18000:]).max() > 1000


def test_export_precise_and_second_track(source, tmp_path):
    from local_subtitle.media import probe, export_clip, extract_audio
    from local_subtitle.domain import Clip
    import numpy as np
    info = probe(source)
    clip = Clip("b", 520, 1800, "en", info.audio_tracks[1].index)
    out = export_clip(info, clip, tmp_path / "另存.mp4", threading.Event())
    exported = probe(out)
    assert abs(exported.duration_ms - 1280) <= 45
    assert abs(exported.start_ms) <= 1
    wav = extract_audio(info, clip, tmp_path / "second.wav", threading.Event())
    with wave.open(str(wav)) as stream:
        data = np.frombuffer(stream.readframes(16000), dtype=np.int16)
    assert abs(data[:1000]).max() > 1000  # Track 1 would still be silent here.


def test_cancelled_does_not_leave_partial(source, tmp_path):
    from local_subtitle.media import probe, export_clip, Cancelled
    from local_subtitle.domain import Clip
    event = threading.Event()
    event.set()
    target = tmp_path / "cancelled.mp4"
    with pytest.raises(Cancelled):
        export_clip(probe(source), Clip("c", 0, 2000, "ja", 1), target, event)
    assert not target.exists()


def test_corrupt_file_error_is_actionable(tmp_path):
    from local_subtitle.media import probe, MediaError
    bad = tmp_path / "坏视频.mp4"
    bad.write_bytes(b"not a video")
    with pytest.raises(MediaError):
        probe(bad)
