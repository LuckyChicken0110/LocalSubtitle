"""Score independently annotated references against saved hypotheses."""
import argparse
import json
from pathlib import Path
from local_subtitle.evaluation import score_sample

parser = argparse.ArgumentParser()
parser.add_argument("manifest", type=Path)
parser.add_argument("hypotheses", type=Path, help="JSON map: sample id -> text/events")
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
hypotheses = json.loads(args.hypotheses.read_text(encoding="utf-8"))
results = []
for sample in manifest["samples"]:
    if not sample.get("reference_verified") or not sample.get("license"):
        results.append({"id": sample["id"], "status": "unverified_reference"})
        continue
    hyp = hypotheses.get(sample["id"])
    if hyp is None:
        results.append({"id": sample["id"], "status": "missing_hypothesis"})
        continue
    results.append({"id": sample["id"], "status": "scored", **score_sample(
        sample["text"], hyp["text"], reference_events=sample.get("events", []),
        hypothesis_events=hyp.get("events", []))})
report = {"coverage_complete": bool(results) and all(r["status"] == "scored" for r in results), "results": results}
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(report, ensure_ascii=False))
