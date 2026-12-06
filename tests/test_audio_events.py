from pathlib import Path
import numpy as np
import pytest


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


@pytest.mark.parametrize("label,non_target,speech", [("Crackle", .0668, .0176), ("Walk, footsteps", .3241, .0315)])
def test_joint_non_speech_evidence_flags_environment_hallucinations(monkeypatch, label, non_target, speech):
    from local_subtitle.recognition import audio_events as module
    analysis = {"action": "review", "reason": "uncertain", "speech": speech, "vocalization": .0013,
                "singing": 0, "non_target": non_target, "top_labels": [(label, non_target)]}
    class Classifier:
        def __init__(self, folder):
            pass
        def classify(self, audio):
            return dict(analysis)
    monkeypatch.setattr(module, "EventClassifier", Classifier)
    result = {"start": 0, "end": 4, "text": "字幕をご視聴頂きましてありがとうございました", "no_speech_prob": .64, "avg_logprob": -.94}
    items = module.analyze_results([result], np.ones(5 * 16000), Path("unused"))
    assert items[0]["audio_event"]["action"] == "exclude_candidate"
    assert items[0]["text"] == result["text"]


@pytest.mark.parametrize("speech,vocal,label,no_speech", [(.08, .001, "Crackle", .9), (.01, .03, "Crackle", .9),
    (.01, .001, "Music", .9), (.01, .001, "Crackle", .2)])
def test_joint_evidence_does_not_reject_uncertain_voice_or_music(speech, vocal, label, no_speech):
    from local_subtitle.recognition.audio_events import combine_event_evidence
    original = {"action": "review", "reason": "uncertain", "speech": speech, "vocalization": vocal,
                "non_target": .2, "top_labels": [(label, .2)]}
    result = combine_event_evidence(original, {"no_speech_prob": no_speech, "avg_logprob": -.9})
    assert result["action"] == "review"
    assert original["action"] == "review"


@pytest.mark.parametrize("overlap", ["Music", "Singing"])
def test_joint_environment_evidence_keeps_strong_music_overlap_for_review(overlap):
    from local_subtitle.recognition.audio_events import classify_policy, combine_event_evidence
    from local_subtitle.recognition.pipeline import map_results
    from local_subtitle.domain import Clip
    analysis = classify_policy({"Crackle": .64, overlap: .63, "Speech": .01, "Breathing": .001})
    analysis["top_labels"] = [("Crackle", .64), (overlap, .63)]
    result = {"start": 0, "end": 2, "text": "はぁー", "no_speech_prob": .9, "avg_logprob": -.9}
    result["audio_event"] = combine_event_evidence(analysis, result)
    assert result["audio_event"]["action"] == "review"
    cue = map_results(Clip("vocal", 0, 3000, "ja", 0), [result], "conservative")[0]
    assert not cue.excluded
    assert cue.text == "はぁー"


def test_singing_sublabels_and_vocalization_dominant_classification():
    from local_subtitle.recognition.audio_events import classify_policy
    female_singing = classify_policy({"Female singing": 0.78, "Speech": 0.02})
    assert female_singing["action"] == "exclude_candidate"
    assert female_singing["singing"] == 0.78
    synth_overlap = classify_policy({"Synthetic singing": 0.5, "Speech": 0.6})
    assert synth_overlap["action"] == "review"
    pure_vocal = classify_policy({"Sigh": 0.75, "Speech": 0.04})
    assert pure_vocal["vocalization_dominant"] is True
    emotional_dialogue = classify_policy({"Sigh": 0.45, "Speech": 0.72})
    assert emotional_dialogue["action"] == "keep"
    assert emotional_dialogue["vocalization_dominant"] is False


def test_cue_audio_window_avoids_crosstalk_between_adjacent_cues():
    from local_subtitle.recognition.audio_events import cue_audio_window
    results = [{"start": 0.0, "end": 5.0}, {"start": 5.0, "end": 10.0}]
    left0, right0 = cue_audio_window(results, 0, 10.0)
    left1, right1 = cue_audio_window(results, 1, 10.0)
    assert (left0, right0) == (0.0, 5.0)
    assert (left1, right1) == (5.0, 10.0)
