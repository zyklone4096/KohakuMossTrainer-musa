#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON="${MUSA_PYTHON:-python}"

"$PYTHON" - <<'PY'
import torch
import torch_musa
from packaging.version import Version

if not torch.musa.is_available():
    raise SystemExit("A working vendor PyTorch / torch_musa environment is required")
if not Version("2.11") <= Version(torch.__version__) < Version("2.15"):
    raise SystemExit("Supported MUSA torch versions: >=2.11,<2.15")
print("MUSA:", torch.__version__, torch_musa.__version__, torch.musa.get_device_name(0))
PY

CONSTRAINTS="$(mktemp)"
trap 'rm -f -- "$CONSTRAINTS"' EXIT
"$PYTHON" - > "$CONSTRAINTS" <<'PY'
from importlib.metadata import PackageNotFoundError, version

for name in ("torch", "torch_musa", "triton", "torchvision", "torchaudio"):
    try:
        print(f"{name}=={version(name)}")
    except PackageNotFoundError:
        pass
PY

uv pip install --python "$PYTHON" --constraint "$CONSTRAINTS" -e "${ROOT}[musa]"
"$PYTHON" -m kohakumoss.cli.doctor
