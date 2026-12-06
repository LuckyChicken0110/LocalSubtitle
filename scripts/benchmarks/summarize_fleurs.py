"""Register verified FLEURS references and summarize saved real inference results."""
import hashlib
import json
from pathlib import Path
from local_subtitle.evaluation import evaluate_manifest
from local_subtitle.storage import atomic_write

root = Path(__file__).resolve().parents[1]
evaluation = root / "evaluation"
manifest_path = evaluation / "manifest.json"
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
manifest["samples"] = [s for s in manifest["samples"] if not s["id"].startswith("fleurs-")]
hypotheses, summaries = {}, []
verification = json.loads((evaluation / "results/fleurs/source-verification.json").read_text(encoding="utf-8"))
for language in ("zh", "ja", "en", "ko"):
    metadata = json.loads((evaluation / f"audio/fleurs/{language}/samples.json").read_text(encoding="utf-8"))
    proof = next(p for p in verification if p["language"] == language)
    assert proof["status"] == "passed" and proof["source_sha256"] == metadata["source_lfs"]["oid"]
    report = json.loads((evaluation / f"results/fleurs/{language}-small.json").read_text(encoding="utf-8"))
    assert report["source_revision"] == metadata["revision"] and len(report["cases"]) == 10
    cases = {case["file"]: case for case in report["cases"]}
    for sample in metadata["samples"]:
        file = sample["file"]
        audio = evaluation / f"audio/fleurs/{language}/{file}"
        assert hashlib.sha256(audio.read_bytes()).hexdigest() == sample["sha256"]
        case = cases[file]
        assert case["reference"] == sample["raw_transcription"]
        identity = f"fleurs-{language}-{Path(file).stem}"
        manifest["samples"].append({
            "id": identity, "path": f"audio/fleurs/{language}/{file}", "language": language,
            "categories": ["dialogue"], "recording_style": "read_speech",
            "license": "CC BY 4.0; Google FLEURS", "source": "https://huggingface.co/datasets/google/fleurs",
            "source_revision": metadata["revision"], "source_path": metadata["source_path"],
            "source_sha256": proof["source_sha256"], "audio_sha256": sample["sha256"],
            "selection": metadata["selection"], "reference_verified": True, "quality_eligible": True,
            "reference_kind": "dataset transcript; source and audio hash verified; not independently reannotated",
            "text": sample["raw_transcription"], "result": f"results/fleurs/{language}-small.json",
        })
        hypotheses[identity] = {"text": case["text"]}
    summaries.append({"language": language, "samples": 10, "device": report["device"],
                      "micro_raw_cer": report["micro_raw_cer"],
                      "seconds": sum(case["seconds"] for case in report["cases"])})
atomic_write(manifest_path, json.dumps(manifest, ensure_ascii=False, indent=2))
target = evaluation / "results/fleurs"
atomic_write(target / "hypotheses.json", json.dumps(hypotheses, ensure_ascii=False, indent=2))
coverage = evaluate_manifest(manifest, hypotheses)
atomic_write(target / "coverage.json", json.dumps(coverage, ensure_ascii=False, indent=2))
print(json.dumps({"benchmarks": summaries, "missing_languages": coverage["missing_languages"],
                  "missing_categories": coverage["missing_categories"],
                  "quality_accepted": coverage["quality_accepted"]}, ensure_ascii=False, indent=2))
