"""Preserve installed distribution license texts with version provenance."""
from importlib import metadata
from pathlib import Path
import json
import shutil
import sys

target = Path(sys.argv[1])
manifest = []
for distribution in metadata.distributions():
    name = distribution.metadata.get("Name", "unknown")
    folder = target / name
    files = []
    for file in distribution.files or []:
        if any(word in file.name.lower() for word in ("license", "copying", "notice")):
            source = Path(distribution.locate_file(file))
            if source.is_file():
                folder.mkdir(parents=True, exist_ok=True)
                output = folder / file.name
                if not output.exists():
                    shutil.copyfile(source, output)
                files.append(file.name)
    manifest.append({"name": name, "version": distribution.version, "license": distribution.metadata.get("License-Expression", distribution.metadata.get("License", "")), "files": files})
(target / "component-manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
