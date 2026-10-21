"""Catch lost human vocalizations and hallucinations on non-speech."""
import unittest


def test_vocalization_omission_is_not_counted_as_success():
    from local_subtitle.evaluation import score_sample
    result = score_sample("はぁ", "", reference_events=[(100, 400)], hypothesis_events=[])
    assert result["cer"] == 1.0
    assert result["event_recall"] == 0.0


def test_non_speech_text_is_reported_as_extra():
    from local_subtitle.evaluation import score_sample
    result = score_sample("", "ありがとう", reference_events=[], hypothesis_events=[(0, 500)])
    assert result["extra_events"] == 1
    assert result["inserted_characters"] == 5


def test_missing_reference_rejected():
    from local_subtitle.evaluation import score_sample
    with unittest.TestCase().assertRaises(ValueError):
        score_sample(None, "hello")


def test_event_matching_is_one_to_one():
    from local_subtitle.evaluation import score_sample
    result = score_sample("あ", "ああ", reference_events=[(0, 500)], hypothesis_events=[(0, 300), (100, 400)])
    assert result["event_recall"] == 1.0
    assert result["extra_events"] == 1


def test_non_space_language_does_not_report_unsegmented_word_error():
    from local_subtitle.evaluation import score_sample
    assert score_sample("你好，欢迎", "你好,欢迎")["wer"] is None


def test_scoring_one_language_cannot_claim_required_multilingual_coverage():
    from local_subtitle.evaluation import evaluate_manifest
    manifest = {"required_languages": ["en", "ja"], "required_categories": ["dialogue", "cry"], "samples": [
        {"id": "one", "language": "en", "categories": ["dialogue"], "license": "test", "reference_verified": True,
         "quality_eligible": True, "text": "hello"}]}
    result = evaluate_manifest(manifest, {"one": {"text": "hello"}})
    assert not result["coverage_complete"]
    assert result["missing_languages"] == ["ja"]
    assert result["missing_categories"] == ["cry"]


def test_synthetic_reference_is_scored_but_cannot_fill_quality_coverage():
    from local_subtitle.evaluation import evaluate_manifest
    manifest = {"required_languages": ["zh"], "required_categories": ["dialogue"], "samples": [
        {"id": "tts", "language": "zh", "categories": ["dialogue"], "license": "local", "reference_verified": True,
         "quality_eligible": False, "text": "你好"}]}
    result = evaluate_manifest(manifest, {"tts": {"text": "你好"}})
    assert result["results"][0]["cer"] == 0
    assert not result["coverage_complete"]


def test_vocalization_coverage_requires_annotated_event_timing():
    from local_subtitle.evaluation import evaluate_manifest
    sample = {"id": "cry", "language": "ja", "categories": ["cry"], "license": "test", "reference_verified": True,
              "quality_eligible": True, "text": "んぐっ"}
    manifest = {"required_languages": ["ja"], "required_categories": ["cry"], "samples": [sample]}
    assert not evaluate_manifest(manifest, {"cry": {"text": "んぐっ"}})["coverage_complete"]
    sample["events"] = [(100, 900)]
    result = evaluate_manifest(manifest, {"cry": {"text": "んぐっ", "events": [(120, 910)]}})
    assert result["coverage_complete"]
    assert result["results"][0]["event_recall"] == 1


def test_empty_manifest_cannot_claim_coverage():
    from local_subtitle.evaluation import evaluate_manifest
    assert not evaluate_manifest({"samples": []}, {})["coverage_complete"]


def test_dialogue_requirement_must_be_covered_in_each_required_language():
    from local_subtitle.evaluation import evaluate_manifest
    manifest = {"required_languages": ["en", "ja"], "required_categories": ["dialogue", "cry"], "samples": [
        {"id": "en", "language": "en", "categories": ["dialogue"], "license": "test", "reference_verified": True,
         "quality_eligible": True, "text": "hello"},
        {"id": "ja", "language": "ja", "categories": ["cry"], "events": [(0, 1000)], "license": "test",
         "reference_verified": True, "quality_eligible": True, "text": "うぅ"}]}
    result = evaluate_manifest(manifest, {"en": {"text": "hello"}, "ja": {"text": "うぅ", "events": [(0, 1000)]}})
    assert not result["coverage_complete"]
    assert result["missing_dialogue_languages"] == ["ja"]


if __name__ == "__main__":
    suite = unittest.TestSuite(unittest.FunctionTestCase(f) for name, f in list(globals().items()) if name.startswith("test_"))
    raise SystemExit(not unittest.TextTestRunner().run(suite).wasSuccessful())
