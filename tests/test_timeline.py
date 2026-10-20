import unittest


class TimelineTests(unittest.TestCase):
    def test_source_and_clip_srt_preserve_text(self):
        from local_subtitle.domain import Cue
        from local_subtitle.timeline import render_srt
        cues = [Cue("a", "c", 10000, 12000, "はぁー、ははは\n안녕", ["uncertain"])]
        self.assertEqual(render_srt(cues), "1\n00:00:10,000 --> 00:00:12,000\nはぁー、ははは\n안녕\n")
        self.assertEqual(render_srt(cues, start_ms=10000, end_ms=15000), "1\n00:00:00,000 --> 00:00:02,000\nはぁー、ははは\n안녕\n")

    def test_clipping_drops_empty_and_sorts(self):
        from local_subtitle.domain import Cue
        from local_subtitle.timeline import render_srt
        cues = [Cue("b", "c", 14000, 18000, "B"), Cue("a", "c", 9000, 11000, "A"), Cue("x", "c", 8000, 10000, "X")]
        self.assertEqual(render_srt(cues, start_ms=10000, end_ms=15000), "1\n00:00:00,000 --> 00:00:01,000\nA\n\n2\n00:00:04,000 --> 00:00:05,000\nB\n")

    def test_clip_validation_overlap_and_bounds(self):
        from local_subtitle.domain import Clip, validate_clips
        for clips in ([Clip("a", 0, 0, "ja", 1)], [Clip("a", -1, 50, "en", 1)],
                      [Clip("a", 0, 101, "zh", 1)],
                      [Clip("a", 0, 60, "ja", 1), Clip("b", 50, 100, "en", 1)]):
            with self.assertRaises(ValueError):
                validate_clips(clips, 100)
        validate_clips([Clip("a", 0, 50, "ja", 1), Clip("b", 50, 100, "en", 1)], 100)

    def test_time_parser_rejects_invalid_fields(self):
        from local_subtitle.timeline import parse_time, format_time
        self.assertEqual(parse_time("01:02:03.045"), 3723045)
        self.assertEqual(format_time(3723045), "01:02:03.045")
        for value in ("1:99:00", "-1", "nan", "abc"):
            with self.assertRaises(ValueError):
                parse_time(value)


if __name__ == "__main__":
    unittest.main()
