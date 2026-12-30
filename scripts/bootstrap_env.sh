#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON_BIN="${PYTHON_BIN:-python3.10}"
"$PYTHON_BIN" -c "import sys,platform; assert sys.version_info[:2]==(3,10) and platform.system()=='Linux' and platform.machine()=='x86_64', 'Expected Linux x86_64 Python 3.10'"
envdir="${FPPI_VENV:-.venv}"
if [[ ! -x "$envdir/bin/python" ]]; then
    "$PYTHON_BIN" -m venv "$envdir"
fi
py="$envdir/bin/python"
"$py" -c "import sys; assert sys.prefix != sys.base_prefix and sys.version_info[:2] == (3,10)"
"$py" -m pip install 'pip>=23' 'setuptools>=68,<80' wheel
"$py" -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.10.0 torchvision==0.25.0
"$py" -m pip install -r configs/env/requirements_transfer.txt
"$py" -m pip install -e . --no-deps --no-build-isolation
"$py" -m pip check
"$py" -m fppi doctor
"$py" -m fppi plan
