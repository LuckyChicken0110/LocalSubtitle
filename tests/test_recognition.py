import threading
from pathlib import Path
import pytest
from local_subtitle.domain import Clip


def test_relative_results_map_once_and_preserve_vocalization():
    from local_subtitle.recognition.pipeline import map_results
    clip = Clip("a", 10000, 15000, "ja", 1)
    cues = map_results(clip, [{"start": 0.2, "end": 1.1, "text": "はぁー、ははは", "avg_logprob": -1.2, "no_speech_prob": 0.1}])
    assert (cues[0].start_ms, cues[0].end_ms) == (10200, 11100)
    assert cues[0].text == "はぁー、ははは"
    assert cues[0].review_reasons


def test_bad_and_empty_spans_do_not_become_fake_cues():
    from local_subtitle.recognition.pipeline import map_results
    clip = Clip("a", 0, 1000, "ko", 1)
    cues = map_results(clip, [{"start": 2, "end": 3, "text": "bad"}, {"start": 0, "end": .5, "text": "  "}])
    assert cues == []


@pytest.mark.parametrize("text", ["…", "？！", "♪"])
def test_punctuation_only_result_marks_missing_phonetic_text_without_rewriting(text):
    from local_subtitle.recognition.pipeline import map_results
    cue = map_results(Clip("vocal", 0, 2000, "ja", 1), [{"start": .1, "end": 1.5, "text": text}])[0]
    assert cue.text == text
    assert not cue.excluded
    assert any("未识别出文字" in reason for reason in cue.review_reasons)


def test_missing_model_explains_local_resource_requirement(tmp_path):
    from local_subtitle.recognition.resources import inspect_model
    with pytest.raises(ValueError, match="模型"):
        inspect_model(tmp_path)


def test_cuda_failure_does_not_kill_parent_process(tmp_path):
    from local_subtitle.recognition.pipeline import run_worker
    request = {"audio": str(tmp_path / "missing.wav"), "model_path": str(tmp_path / "missing"), "language": "ja", "device": "cuda"}
    with pytest.raises(RuntimeError):
        run_worker(request, threading.Event())


def test_resource_download_cancel_does_not_create_valid_model(tmp_path):
    from local_subtitle.recognition.resources import download_model, inspect_model
    from local_subtitle.media import Cancelled
    event = threading.Event()
    event.set()
    target = tmp_path / "model"
    with pytest.raises(Cancelled):
        download_model(target, cancel=event)
    with pytest.raises(ValueError):
        inspect_model(target)


def test_import_accepts_ct2_json_vocabulary(tmp_path):
    from local_subtitle.recognition.resources import inspect_model
    for name, content in {"config.json": "{}", "tokenizer.json": "{}", "vocabulary.json": "[]", "model.bin": "data"}.items():
        (tmp_path / name).write_text(content, encoding="utf-8")
    assert inspect_model(tmp_path)["bytes"] > 0


def test_repetition_is_flagged_without_deleting_real_vocalization():
    from local_subtitle.recognition.pipeline import map_results
    clip = Clip("a", 0, 2000, "ja", 1)
    text = "はぁ、" * 20
    cue = map_results(clip, [{"start": 0, "end": 2, "text": text}])[0]
    assert cue.text == text
    assert any("重复" in reason for reason in cue.review_reasons)


def test_word_segmentation_preserves_text_and_timing():
    from local_subtitle.recognition.segmenting import split_words
    words = [{"word": "At", "start": 0.2, "end": 0.3}, {"word": " your", "start": 0.3, "end": 0.5},
             {"word": " service.", "start": 0.5, "end": 1.0}, {"word": " Jarvis!", "start": 2, "end": 2.5}]
    result = split_words(words, "en")
    assert [(s["start"], s["end"], s["text"]) for s in result] == [(0.2, 1.0, "At your service."), (2, 2.5, "Jarvis!")]
    japanese = [{"word": "はぁー", "start": 0, "end": 1}, {"word": "はぁ", "start": 1.1, "end": 2}]
    assert split_words(japanese, "ja")[0]["text"] == "はぁーはぁ"


def test_optional_japanese_model_does_not_replace_other_languages():
    from local_subtitle.domain import Settings
    from local_subtitle.recognition.pipeline import resolve_models
    settings = Settings(model_path="base", japanese_model_path="anime")
    assert resolve_models(settings, "ja") == (Path("anime"), Path("base"))
    for language in ("en", "zh", "ko"):
        assert resolve_models(settings, language) == (Path("base"), None)


def test_normal_high_confidence_cue_has_no_review_noise():
    from local_subtitle.recognition.pipeline import map_results
    clip = Clip("a", 0, 5000, "zh", 1)
    cues = map_results(clip, [{
        "start": 0.5, "end": 2.5, "text": "今天天气真好。",
        "avg_logprob": -0.2, "no_speech_prob": 0.05,
        "audio_event": {"action": "keep", "reason": ""},
    }])
    assert len(cues) == 1
    assert cues[0].review_reasons == []


def test_segmentation_splits_ellipsis_and_long_pause_comma_without_orphan_punctuation():
    from local_subtitle.recognition.segmenting import split_words
    words = [
        {"word": "…", "start": 0.0, "end": 0.42},
        {"word": "は", "start": 0.42, "end": 0.98},
        {"word": "ぁ", "start": 0.98, "end": 1.88},
        {"word": "…", "start": 1.88, "end": 2.66},
        {"word": "今日", "start": 2.66, "end": 3.20},
        {"word": "も", "start": 3.20, "end": 3.50},
        {"word": "、", "start": 3.50, "end": 3.95},
        {"word": "遅刻", "start": 3.95, "end": 8.80},
        {"word": "。", "start": 8.80, "end": 9.30},
    ]
    parts = split_words(words, "ja")
    assert [p["text"] for p in parts] == ["…はぁ…", "今日も、", "遅刻。"]
    # Leading/trailing silence absorbed into ellipsis is trimmed gently.
    assert parts[0]["start"] >= 0.30 and parts[0]["end"] <= 2.10
    # Final period does not become an orphan punctuation-only cue even past 6s.
    assert parts[-1]["text"] == "遅刻。"
