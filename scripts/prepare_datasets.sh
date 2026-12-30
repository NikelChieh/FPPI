#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec "${FPPI_VENV:-.venv}/bin/python" -m fppi prepare "$@"
