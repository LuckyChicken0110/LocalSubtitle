"""Optional app-local NVIDIA runtime. No system installation or PATH changes."""
import os
from pathlib import Path

_handles = []


def configure_cuda(runtime_root: Path) -> list[Path]:
    if os.name != "nt":
        return []
    paths = []
    for relative in ("nvidia/cublas/bin", "nvidia/cuda_runtime/bin", "nvidia/cudnn/bin"):
        folder = Path(runtime_root) / relative
        if folder.is_dir():
            folder = folder.resolve()
            _handles.append(os.add_dll_directory(str(folder)))
            paths.append(folder)
    if paths:
        # C++ runtimes may use LoadLibrary directly. This is this worker's
        # environment only; no registry, machine or user PATH is modified.
        os.environ["PATH"] = os.pathsep.join(str(p) for p in paths) + os.pathsep + os.environ.get("PATH", "")
    return paths
