import json
from pathlib import Path
import pytest
from local_subtitle.domain import Project, Clip, Cue, Settings


def test_project_roundtrip_retains_edits(tmp_path):
    from local_subtitle.storage import save_project, load_project
    p = Project(source_path="D:/原片.mkv", duration_ms=15000, clips=[Clip("a", 10000, 15000, "ja", 1)],
                cues=[Cue("x", "a", 10000, 11000, "はぁー", ["review"])])
    target = tmp_path / "项目.lsub"
    save_project(p, target)
    assert load_project(target) == p


def test_cache_identity_and_clear_never_follow_links(tmp_path):
    from local_subtitle.storage import CacheManager
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source")
    cache = CacheManager(tmp_path / "cache")
    clip = Clip("a", 0, 1000, "ja", 1)
    first = cache.key(source, clip, Settings())
    assert first != cache.key(source, clip, Settings(device="cuda"))
    assert first != cache.key(source, Clip("a", 0, 1000, "ja", 2), Settings())
    cache.path(first, ".wav").write_bytes(b"cached")
    elsewhere = tmp_path / "saved.mp4"
    elsewhere.write_bytes(b"keep")
    assert cache.size() == 6
    cache.clear_owned_cache()
    assert cache.size() == 0
    assert elsewhere.read_bytes() == b"keep"
    assert source.read_bytes() == b"source"


def test_atomic_failure_preserves_old_file(tmp_path, monkeypatch):
    from local_subtitle.storage import atomic_write
    import local_subtitle.storage as storage
    target = tmp_path / "project.lsub"
    target.write_text("old", encoding="utf-8")
    def fail(*_):
        raise OSError("disk full")
    monkeypatch.setattr(storage.os, "replace", fail)
    with pytest.raises(OSError):
        atomic_write(target, "new")
    assert target.read_text() == "old"
    assert list(tmp_path.iterdir()) == [target]


def test_invalid_project_version_and_orphan_cue_rejected(tmp_path):
    from local_subtitle.storage import load_project, save_project
    target = tmp_path / "bad.lsub"
    target.write_text('{"version": 99}', encoding="utf-8")
    with pytest.raises(ValueError):
        load_project(target)
    with pytest.raises(ValueError):
        save_project(Project(duration_ms=100, cues=[Cue("x", "missing", 0, 50, "bad")]), target)


def test_legacy_audio_event_retry_history_migrates_to_text_history(tmp_path):
    from local_subtitle.storage import load_project
    legacy_payload = {
        "version": 1,
        "source_path": "D:/sample.mp4",
        "source_fingerprint": "abc",
        "duration_ms": 5000,
        "clips": [{"id": "c1", "start_ms": 0, "end_ms": 5000, "language": "ja", "audio_stream_index": 1}],
        "cues": [{
            "id": "q1", "clip_id": "c1", "start_ms": 500, "end_ms": 1500, "text": "はぁ",
            "review_reasons": [], "excluded": False,
            "audio_event": {"action": "keep", "_text_retry_history": [{"before": "…", "after": "はぁ"}]},
        }],
        "settings": {},
    }
    target = tmp_path / "legacy.lsub"
    target.write_text(json.dumps(legacy_payload), encoding="utf-8")
    loaded = load_project(target)
    cue = loaded.cues[0]
    assert cue.text_history == [{"before": "…", "after": "はぁ"}]
    assert "_text_retry_history" not in cue.audio_event
