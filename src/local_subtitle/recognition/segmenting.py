"""Split at recognized word boundaries without paraphrasing or deduplicating."""
import unicodedata


def has_content(text: str) -> bool:
    return any(unicodedata.category(c)[0] in {"L", "N"} for c in text)


def is_punct_only(text: str) -> bool:
    return bool(text.strip()) and not has_content(text)


def split_words(words: list[dict], language: str) -> list[dict]:
    limit = 42 if language in ("zh", "ja", "ko") else 76
    groups = []
    current = []

    def flush():
        if not current:
            return
        text = "".join(w["word"] for w in current).strip()
        if text:
            start = current[0]["start"]
            end = current[-1]["end"]
            content_indices = [i for i, w in enumerate(current) if has_content(w["word"])]
            if content_indices:
                first_c, last_c = content_indices[0], content_indices[-1]
                if first_c > 0 and current[first_c]["start"] - start > 0.15:
                    start = max(start, current[first_c]["start"] - 0.08)
                if last_c < len(current) - 1 and end - current[last_c]["end"] > 0.25:
                    end = min(end, current[last_c]["end"] + 0.15)
            if end > start:
                groups.append({"start": start, "end": end, "text": text})
        current.clear()

    for word in words:
        if current:
            cur_has_content = any(has_content(w["word"]) for w in current)
            prev = current[-1]
            prev_text = prev["word"].rstrip()
            prev_ended = cur_has_content and (
                prev_text.endswith((".", "!", "?", "。", "！", "？", "…", "..."))
                or (prev_text.strip() in {"、", ",", "，"} and (prev["end"] - prev["start"]) >= 0.35)
            )
            gap_split = word["start"] - prev["end"] > 0.6
            next_is_punct = is_punct_only(word["word"])
            length_split = (not next_is_punct) and (
                len("".join(w["word"] for w in current)) + len(word["word"]) > limit
                or word["end"] - current[0]["start"] > 6
            )
            if prev_ended or gap_split or length_split:
                flush()
        current.append(word)
    flush()
    return groups
