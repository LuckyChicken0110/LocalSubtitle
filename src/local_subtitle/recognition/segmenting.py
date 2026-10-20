"""Split at recognized word boundaries without paraphrasing or deduplicating."""


def split_words(words: list[dict], language: str) -> list[dict]:
    limit = 42 if language in ("zh", "ja", "ko") else 76
    groups = []
    current = []
    def flush():
        if current:
            text = "".join(w["word"] for w in current).strip()
            if text:
                groups.append({"start": current[0]["start"], "end": current[-1]["end"], "text": text})
            current.clear()
    for word in words:
        if current and (len("".join(w["word"] for w in current)) + len(word["word"]) > limit
                        or word["end"] - current[0]["start"] > 6
                        or word["start"] - current[-1]["end"] > 0.6
                        or current[-1]["word"].rstrip().endswith((".", "!", "?", "。", "！", "？"))):
            flush()
        current.append(word)
    flush()
    return groups
