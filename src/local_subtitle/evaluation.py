"""Audio quality scoring; references must be independently annotated."""
from __future__ import annotations
import re


def evaluate_manifest(manifest: dict, hypotheses: dict) -> dict:
    """Report measured coverage separately from execution and accuracy.

    Only explicitly eligible, verified references count toward quality coverage.
    Synthetic or exploratory samples may still be scored as functional fixtures.
    """
    vocal_categories = {"spoken_onomatopoeia", "laugh", "breath", "cry", "scream", "short_vocalization"}
    results, languages, categories, dialogue_languages = [], set(), set(), set()
    for sample in manifest.get("samples", []):
        identity = sample["id"]
        if not sample.get("reference_verified") or not sample.get("license") or not isinstance(sample.get("text"), str):
            results.append({"id": identity, "status": "unverified_reference"})
            continue
        hypothesis = hypotheses.get(identity)
        if hypothesis is None:
            results.append({"id": identity, "status": "missing_hypothesis"})
            continue
        results.append({"id": identity, "status": "scored", **score_sample(
            sample["text"], hypothesis["text"], reference_events=sample.get("events", []),
            hypothesis_events=hypothesis.get("events", []))})
        if sample.get("quality_eligible") is True:
            if sample.get("language"):
                languages.add(sample["language"])
                if "dialogue" in sample.get("categories", []):
                    dialogue_languages.add(sample["language"])
            categories.update(category for category in sample.get("categories", [])
                              if category not in vocal_categories or sample.get("events"))
    missing_languages = sorted(set(manifest.get("required_languages", [])) - languages)
    missing_categories = sorted(set(manifest.get("required_categories", [])) - categories)
    missing_dialogue_languages = sorted(set(manifest.get("required_languages", [])) - dialogue_languages) if "dialogue" in manifest.get("required_categories", []) else []
    return {"coverage_complete": bool(languages or categories) and not missing_languages and not missing_categories and not missing_dialogue_languages,
            "missing_languages": missing_languages, "missing_categories": missing_categories,
            "missing_dialogue_languages": missing_dialogue_languages,
            "quality_coverage_languages": sorted(languages), "quality_coverage_categories": sorted(categories),
            "quality_accepted": False, "quality_note": "Coverage is not accuracy acceptance; thresholds and listening review are separate",
            "results": results}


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
