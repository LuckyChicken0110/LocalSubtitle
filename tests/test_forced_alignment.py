def test_zero_length_vocalization_is_merged_without_losing_text():
    from local_subtitle.recognition.forced_alignment import repair_word_spans
    words = [{"word": "はぁー、", "start": .2, "end": .2}, {"word": "やめて", "start": .2, "end": 1.0}]
    result = repair_word_spans(words, 2)
    assert result == [{"word": "はぁー、やめて", "start": .2, "end": 1.0}]


def test_unaligned_tail_and_fully_unaligned_text_survive_for_review():
    from local_subtitle.recognition.forced_alignment import repair_word_spans
    assert repair_word_spans([{"word": "あ", "start": 0, "end": 1}, {"word": "っ", "start": 1, "end": 1}], 2)[0]["word"] == "あっ"
    assert repair_word_spans([{"word": "くぅ…", "start": 0, "end": 0}], 2) == [{"word": "くぅ…", "start": 0, "end": 2}]
