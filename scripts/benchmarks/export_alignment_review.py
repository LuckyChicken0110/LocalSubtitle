"""Build local Chinese review SRTs from saved experiments; never marks quality passed."""
from dataclasses import replace
import json
from pathlib import Path
import re
import shutil
import unicodedata
from local_subtitle.domain import Cue
from local_subtitle.recognition.forced_alignment import repair_word_spans
from local_subtitle.recognition.segmenting import split_words
from local_subtitle.storage import atomic_write
from local_subtitle.timeline import render_srt

root = Path(__file__).resolve().parents[1]
folder = root / "evaluation/results/alignment-review-zh"
folder.mkdir(exist_ok=True)
results = json.loads((root / "evaluation/results/fleurs/zh-qwen-alignment-cuda.json").read_text(encoding="utf-8"))
metadata = json.loads((root / "evaluation/audio/fleurs/zh/samples.json").read_text(encoding="utf-8"))
samples = {sample["file"]: sample for sample in metadata["samples"]}
report = {"scope": "Chinese review artifacts from exploratory Qwen transcription/alignment; NOT approved timing",
          "text_quality_accepted": False, "timing_quality_accepted": False, "cases": []}
for case in results["cases"]:
    text = case["original_text"]
    # Restore punctuation from the actual ASR text. The aligner tokenization
    # omits it; do not paraphrase words or reconstruct punctuation from references.
    cursor, words = 0, []
    for word in case["versions"][0]["words"]:
        end = text.find(word["word"], cursor)
        if end < 0:
            raise ValueError(f"Alignment text cannot be mapped literally: {case['file']}")
        omitted = text[cursor:end]
        if any(not (c.isspace() or unicodedata.category(c).startswith("P")) for c in omitted):
            raise ValueError("Aligner omitted non-punctuation text")
        prefix = omitted
        if words:
            # Commas/closing punctuation belong to the preceding subtitle;
            # opening quotes/brackets belong to the following word.
            cut = next((i for i, c in enumerate(omitted)
                        if unicodedata.category(c) in ("Ps", "Pi")), len(omitted))
            words[-1]["word"] += omitted[:cut]
            prefix = omitted[cut:]
        end += len(word["word"])
        words.append({**word, "word": prefix + word["word"]})
        cursor = end
    if not words:
        raise ValueError("No alignment words")
    tail = text[cursor:]
    if any(not (c.isspace() or unicodedata.category(c).startswith("P")) for c in tail):
        raise ValueError("Aligner omitted trailing text")
    words[-1]["word"] += tail
    assert "".join(w["word"] for w in words) == text
    duration_ms = round(samples[case["file"]]["num_samples"] / 16)
    repaired = repair_word_spans(words, duration_ms / 1000)
    parts = split_words(repaired, "zh")
    cues = [Cue(f"{case['id']}-{i}", str(case["id"]), round(p["start"] * 1000),
                round(p["end"] * 1000), p["text"], ["实验对齐，时间与原文待人工审核"])
            for i, p in enumerate(parts)]
    assert all(0 <= c.start_ms < c.end_ms <= duration_ms for c in cues)
    assert re.sub(r"\s", "", "".join(c.text for c in cues)) == re.sub(r"\s", "", text)
    target = folder / Path(case["file"]).stem
    target.mkdir(exist_ok=True)
    shutil.copyfile(root / "evaluation/audio/fleurs/zh" / case["file"], target / "原音.wav")
    zero_srt = render_srt(cues)
    atomic_write(target / "原音字幕-待审核.srt", zero_srt)
    # Exercise the real dual timebase exporter at a known nonzero source offset.
    shifted = [replace(c, start_ms=c.start_ms + 7000, end_ms=c.end_ms + 7000) for c in cues]
    assert render_srt(shifted, start_ms=7000, end_ms=7000 + duration_ms) == zero_srt
    atomic_write(target / "假设源偏移7秒-时间轴验证.srt", render_srt(shifted))
    atomic_write(target / "对照.txt", f"数据集参考（不用于恢复识别标点）：\n{samples[case['file']]['raw_transcription']}\n\n识别原文：\n{text}\n")
    report["cases"].append({"file": case["file"], "cues": len(cues), "duration_ms": duration_ms,
        "zero_spans_before_repair": case["versions"][0]["invalid_spans"],
        "text_and_punctuation_preserved": True, "source_offset_roundtrip_passed": True,
        "folder": str(target.relative_to(root))})
atomic_write(folder / "report.json", json.dumps(report, ensure_ascii=False, indent=2))
atomic_write(folder / "请先阅读.txt", "仅供本地校对：不是准确字幕承诺。原音.wav配对原音字幕-待审核.srt；另一份SRT只验证假设偏移7秒的源时间轴，不对应本文件播放。零时长字符已并入相邻词，原识别文字/标点保留。参考文本、音频来自Google FLEURS，CC BY 4.0；固定来源见项目evaluation/manifest.json。\n")
print(json.dumps({"samples": len(report["cases"]), "cues": sum(c["cues"] for c in report["cases"]),
                  "text_preserved": True, "offset_roundtrip": True, "timing_quality_accepted": False}))
