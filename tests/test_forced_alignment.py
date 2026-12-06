def test_zero_length_vocalization_is_merged_without_losing_text():
    from local_subtitle.recognition.forced_alignment import repair_word_spans
    words = [{"word": "はぁー、", "start": .2, "end": .2}, {"word": "やめて", "start": .2, "end": 1.0}]
    result = repair_word_spans(words, 2)
    assert result == [{"word": "はぁー、やめて", "start": .2, "end": 1.0}]


def test_unaligned_tail_and_fully_unaligned_text_survive_for_review():
    from local_subtitle.recognition.forced_alignment import repair_word_spans
    assert repair_word_spans([{"word": "あ", "start": 0, "end": 1}, {"word": "っ", "start": 1, "end": 1}], 2)[0]["word"] == "あっ"
    assert repair_word_spans([{"word": "くぅ…", "start": 0, "end": 0}], 2) == [{"word": "くぅ…", "start": 0, "end": 2}]


def test_context_alignment_does_not_overlap_adjacent_owned_windows(monkeypatch):
    from types import SimpleNamespace
    import numpy as np
    from local_subtitle.recognition import forced_alignment as module
    monkeypatch.setattr(module, "Tokenizer", lambda *args, **kwargs: SimpleNamespace(encode=lambda text: [1]))

    class Engine:
        def transcribe(self, audio, **kwargs):
            return iter([SimpleNamespace(text="んぐっ", avg_logprob=0, no_speech_prob=0)]), None

    class Aligner:
        hf_tokenizer = None
        model = SimpleNamespace(is_multilingual=True)
        calls = 0

        def feature_extractor(self, audio):
            return audio

        def encode(self, features):
            return features

        def find_alignment(self, *args):
            self.calls += 1
            if self.calls == 1:
                return [[{"word": "んぐっ", "start": 11.7, "end": 11.98}]]
            return [[{"word": "んぐっ", "start": .92, "end": 2.1}]]

    result = module.transcribe_with_aligner(Engine(), Aligner(), np.ones(24 * 16000), "ja")
    assert [r["text"] for r in result] == ["んぐっ", "んぐっ"]
    assert result[1]["start"] >= 12
    assert result[0]["end"] <= result[1]["start"]


def test_right_context_owned_by_next_window_does_not_trigger_text_fallback(monkeypatch):
    from types import SimpleNamespace
    import numpy as np
    from local_subtitle.recognition import forced_alignment as module
    monkeypatch.setattr(module, "Tokenizer", lambda *args, **kwargs: SimpleNamespace(encode=lambda text: [1]))

    class Engine:
        def transcribe(self, audio, **kwargs):
            return iter([SimpleNamespace(text="あっ", avg_logprob=0, no_speech_prob=0)]), None

    class Aligner:
        hf_tokenizer = None
        model = SimpleNamespace(is_multilingual=True)
        calls = 0
        feature_extractor = staticmethod(lambda audio: audio)
        encode = staticmethod(lambda audio: audio)

        def find_alignment(self, *args):
            self.calls += 1
            start = 12.2 if self.calls == 1 else 1.2
            return [[{"word": "あっ", "start": start, "end": start + .2}]]

    results = module.transcribe_with_aligner(Engine(), Aligner(), np.ones(13 * 16000), "ja")
    assert len(results) == 1
    assert results[0]["text"] == "あっ"
    assert 12.19 <= results[0]["start"] <= 12.21


def test_cross_window_orphan_punctuation_merges_into_previous_cue(monkeypatch):
    from types import SimpleNamespace
    import numpy as np
    from local_subtitle.recognition import forced_alignment as module
    monkeypatch.setattr(module, "Tokenizer", lambda *args, **kwargs: SimpleNamespace(encode=lambda text: [1]))

    class Engine:
        def transcribe(self, audio, **kwargs):
            return iter([SimpleNamespace(text="すごい!", avg_logprob=-0.2, no_speech_prob=0.01)]), None

    class Aligner:
        hf_tokenizer = None
        model = SimpleNamespace(is_multilingual=True)
        calls = 0
        feature_extractor = staticmethod(lambda audio: audio)
        encode = staticmethod(lambda audio: audio)

        def find_alignment(self, *args):
            self.calls += 1
            if self.calls == 1:
                return [[{"word": "すごい", "start": 11.2, "end": 11.98}]]
            return [[{"word": "!", "start": 1.05, "end": 1.40}]]

    results = module.transcribe_with_aligner(Engine(), Aligner(), np.ones(14 * 16000), "ja")
    assert len(results) == 1
    assert results[0]["text"] == "すごい!"
    assert results[0]["end"] <= 12.15


def test_plan_chunks_prefers_acoustic_pause_over_hard_12s_cut():
    import numpy as np
    from local_subtitle.recognition.forced_alignment import plan_chunks
    sr = 16000
    audio = np.ones(22 * sr, dtype=np.float32) * 0.5
    # Insert a 400ms acoustic pause at 10.4s-10.8s (within 12s +/- 2.5s window)
    audio[int(10.4 * sr):int(10.8 * sr)] = 0.0
    chunks = plan_chunks(audio, target_s=12.0, search_s=2.5, sr=sr)
    assert len(chunks) == 2
    cut_s = chunks[0][1] / sr
    assert 10.35 <= cut_s <= 10.85
