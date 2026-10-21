"""Score independently annotated references against saved hypotheses."""
import argparse
import json
from pathlib import Path
from local_subtitle.evaluation import evaluate_manifest

parser = argparse.ArgumentParser()
parser.add_argument("manifest", type=Path)
parser.add_argument("hypotheses", type=Path, help="JSON map: sample id -> text/events")
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
hypotheses = json.loads(args.hypotheses.read_text(encoding="utf-8"))
report = evaluate_manifest(manifest, hypotheses)
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(report, ensure_ascii=False))
