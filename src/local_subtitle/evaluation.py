"""Audio quality scoring; references must be independently annotated."""
from __future__ import annotations
import re


def _distance(a, b):
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]


def score_sample(reference: str, hypothesis: str, *, reference_events=(), hypothesis_events=()) -> dict:
    if reference is None or not isinstance(reference, str):
        raise ValueError("A verified reference transcript is required")
    ref = re.sub(r"\s", "", reference)
    hyp = re.sub(r"\s", "", hypothesis)
    matches = {}

    def overlap(a, b):
        intersection = max(0, min(a[1], b[1]) - max(a[0], b[0]))
        union = max(a[1], b[1]) - min(a[0], b[0])
        return intersection / union if union > 0 else 0

    def match(i, seen):
        for j, event in enumerate(hypothesis_events):
            if j in seen or overlap(reference_events[i], event) < 0.3:
                continue
            seen.add(j)
            if j not in matches or match(matches[j], seen):
                matches[j] = i
                return True
        return False

    for i in range(len(reference_events)):
        match(i, set())
    offsets = [max(abs(reference_events[i][0] - hypothesis_events[j][0]),
                   abs(reference_events[i][1] - hypothesis_events[j][1])) for j, i in matches.items()]
    return {
        "cer": _distance(ref, hyp) / len(ref) if ref else None,
        "wer": _distance(reference.split(), hypothesis.split()) / len(reference.split()) if reference.split() and not re.search(r"[\u3040-\u30ff\u3400-\u9fff]", reference) else None,
        "inserted_characters": len(hyp) if not ref else None,
        "event_recall": len(matches) / len(reference_events) if reference_events else None,
        "extra_events": len(hypothesis_events) - len(matches),
        "max_matched_boundary_error_ms": max(offsets) if offsets else None,
    }
