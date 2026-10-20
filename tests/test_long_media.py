"""A long source with an audio track starting near its end."""
from pathlib import Path
import subprocess
import threading
import wave
import numpy as np
from local_subtitle.domain import Clip
from local_subtitle.media import binary, probe, extract_audio


def test_twelve_minute_source_with_late_audio_preserves_timeline(tmp_path):
    source = tmp_path / "long.mkv"
    subprocess.run([binary("ffmpeg"), "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=64x64:r=1:d=720",
                    "-itsoffset", "719", "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
                    "-map", "0:v", "-map", "1:a", "-c:v", "mpeg4", "-c:a", "pcm_s16le", str(source)], check=True)
    media = probe(source)
    assert media.duration_ms == 720000
    audio = extract_audio(media, Clip("late", 719500, 720000, "en", media.audio_tracks[0].index), tmp_path / "last.wav", threading.Event())
    with wave.open(str(audio)) as stream:
        samples = np.frombuffer(stream.readframes(stream.getnframes()), dtype=np.int16)
    assert len(samples) == 8000
    assert abs(samples).max() > 1000
