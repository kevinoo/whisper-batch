#!/usr/bin/env bash
set -euo pipefail

# With the optional NVIDIA wheels installed, expose their shared libraries
# before Python starts (required by the CTranslate2 CUDA runtime on Linux).
NVIDIA_LIBRARY_PATHS="$(python - <<'PY' 2>/dev/null || true
from pathlib import Path
import importlib

paths = []
for package_name in ("nvidia.cublas", "nvidia.cudnn"):
    try:
        package = importlib.import_module(package_name)
    except ImportError:
        continue
    for package_path in package.__path__:
        lib_dir = Path(package_path) / "lib"
        if lib_dir.is_dir():
            paths.append(str(lib_dir))
print(":".join(paths))
PY
)"

if [[ -n "${NVIDIA_LIBRARY_PATHS}" ]]; then
    export LD_LIBRARY_PATH="${NVIDIA_LIBRARY_PATHS}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi

exec python main.py "$@"
