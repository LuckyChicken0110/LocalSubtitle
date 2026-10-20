from pathlib import Path
import numpy as np


def test_ast_features_match_official_reference():
    from local_subtitle.recognition.audio_events import ast_features
    reference = np.load(Path(__file__).parent / "fixtures/ast-reference.npz", allow_pickle=False)
    actual = ast_features(reference["waveform"])
    assert actual.shape == (1, 1024, 128)
    np.testing.assert_allclose(actual[0], reference["features"], atol=2e-5, rtol=2e-5)


def test_event_policy_protects_human_vocalization():
    from local_subtitle.recognition.audio_events import classify_policy
    assert classify_policy({"Laughter": 0.8, "Music": 0.9})["action"] == "keep"
    assert classify_policy({"Breathing": 0.8, "Speech": 0.01})["action"] == "keep"
    assert classify_policy({"Screaming": 0.7, "Singing": 0.7})["action"] == "keep"


def test_event_policy_flags_overlap_and_skips_confident_non_target():
    from local_subtitle.recognition.audio_events import classify_policy
    assert classify_policy({"Speech": 0.6, "Singing": 0.8})["action"] == "review"
    assert classify_policy({"Speech": 0.01, "Singing": 0.85})["action"] == "exclude_candidate"
    assert classify_policy({"Speech": 0.02, "Explosion": 0.9})["action"] == "exclude_candidate"
    assert classify_policy({"Speech": 0.1, "Singing": 0.2})["action"] == "review"


def test_event_exclusion_is_optional_reversible_and_persisted(tmp_path):
    from local_subtitle.domain import Cue, Clip, Project
    from local_subtitle.recognition.pipeline import map_results
    from local_subtitle.storage import save_project, load_project
    from local_subtitle.timeline import render_srt
    result = {"start": 0, "end": 2, "text": "background lyrics", "audio_event": {"action": "exclude_candidate", "reason": "only singing"}}
    clip = Clip("a", 0, 3000, "en", 1)
    reviewed = map_results(clip, [result], event_mode="review")[0]
    excluded = map_results(clip, [result], event_mode="conservative")[0]
    assert not reviewed.excluded
    assert excluded.excluded
    assert excluded.text == "background lyrics"
    assert render_srt([excluded]) == ""
    target = tmp_path / "project.lsub"
    save_project(Project(duration_ms=3000, clips=[clip], cues=[excluded]), target)
    restored = load_project(target).cues[0]
    assert restored.excluded
    restored.excluded = False
    assert "background lyrics" in render_srt([restored])


def test_untranscribed_vocalization_creates_review_row_without_fake_text():
    from local_subtitle.domain import Clip
    from local_subtitle.recognition.pipeline import map_results
    from local_subtitle.timeline import render_srt
    cues = map_results(Clip("a", 0, 3000, "ja", 1), [{"start": .1, "end": 2, "text": "", "vocalization_review": True}])
    assert len(cues) == 1
    assert cues[0].review_reasons
    assert cues[0].text == ""
    assert render_srt(cues) == ""
