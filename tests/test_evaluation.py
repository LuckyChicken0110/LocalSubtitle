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


if __name__ == "__main__":
    suite = unittest.TestSuite(unittest.FunctionTestCase(f) for name, f in list(globals().items()) if name.startswith("test_"))
    raise SystemExit(not unittest.TextTestRunner().run(suite).wasSuccessful())
