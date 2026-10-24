"""Exercise the real packaged exe with bundled resources and system-only PATH."""
import json
import argparse
import os
from pathlib import Path
import subprocess

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("--package", type=Path, default=root / "release/LocalSubtitle")
parser.add_argument("--output", type=Path, default=root / "evaluation/results/portable-current")
arguments = parser.parse_args()
package, target = arguments.package.absolute(), arguments.output.absolute()
target.mkdir(parents=True, exist_ok=True)
environment = dict(os.environ)
system = Path(environment.get("SystemRoot", r"C:\Windows"))
environment["PATH"] = os.pathsep.join(map(str, [system / "System32", system]))
for key in ("PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV"):
    environment.pop(key, None)
model = package / "resources/models/whisper-small"
report = {"scope": "actual frozen exe on development host; not a clean Windows VM", "cases": [], "executable_path": str(package / "LocalSubtitle.exe")}

def invoke(name, flag, request):
    request_path = target / f"{name}-request.json"
    request_path.write_text(json.dumps(request), encoding="utf-8")
    completed = subprocess.run([str(package / "LocalSubtitle.exe"), flag, str(request_path)],
                               env=environment, timeout=300, creationflags=subprocess.CREATE_NO_WINDOW)
    if completed.returncode:
        raise RuntimeError(f"{name}: exe exit {completed.returncode}; inspect {target}")

try:
    output = target / "中文目录"
    invoke("cpu-media-srt", "--verify", {"source": str(root / "test.mp4"), "model": str(model), "output": str(output)})
    cpu = json.loads((output / "report.json").read_text(encoding="utf-8"))
    assert cpu["status"] == "passed"
    report["cases"].append({"name": "cpu-media-srt", **cpu})
    for name, source, language, device, specialist in [
        ("japanese-ast", "test_.mp4", "ja", "cpu", True),
        ("crying-specialist-cuda", "test__.mp4", "ja", "cuda", True),
        ("cuda", "test.mp4", "en", "cuda", False),
        ("environment-fire", "evaluation/audio/esc50/1-17150-A-12.wav", "ja", "cpu", False),
    ]:
        result_path = target / f"{name}-result.json"
        request = {"audio": str(root / source), "model_path": str(model), "language": language, "device": device,
                   "_result_path": str(result_path), "_error_path": str(target / f"{name}-error.txt")}
        if specialist:
            request.update(model_path=str(package / "resources/models/anime-whisper-int8"),
                           alignment_model_path=str(model), event_model_path=str(package / "resources/models/audio-events"))
        elif name == "environment-fire":
            request["event_model_path"] = str(package / "resources/models/audio-events")
        invoke(name, "--worker", request)
        cues = json.loads(result_path.read_text(encoding="utf-8"))
        assert all(c["end"] > c["start"] for c in cues)
        if specialist:
            assert cues and all(c.get("alignment_review") and c.get("audio_event") for c in cues)
            ordered = sorted(cues, key=lambda c: (c["start"], c["end"]))
            assert all(a["end"] <= b["start"] for a, b in zip(ordered, ordered[1:])), "Specialist cue windows overlap"
        elif name == "environment-fire":
            assert all(c.get("audio_event", {}).get("action") == "exclude_candidate" for c in cues)
        else:
            assert any("Jarvis" in c["text"] for c in cues)
        report["cases"].append({"name": name, "status": "passed", "cues": len(cues)})
    assert not list(package.rglob("*.part"))
    assert not list(package.rglob("test*.mp4"))
    assert not list((package / "_internal").rglob("pyarrow")), "dev-only pyarrow runtime was bundled"
    report["status"] = "passed"
except Exception as error:
    report.update(status="failed", error=str(error))
    raise
finally:
    (target / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
