#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
py="${FPPI_VENV:-.venv}/bin/python"
"$py" -m fppi run "$@" --dry-run
mkdir -p outputs/launches
logdir=$(mktemp -d outputs/launches/queue.XXXXXXXX)
setsid bash -c 'd=$1; shift; "$@"; rc=$?; echo "$rc" >"$d/exit"; exit "$rc"' \
  fppi "$logdir" "$py" -u -m fppi run "$@" >"$logdir/log" 2>&1 </dev/null &
echo "$!" > "$logdir/pid"
printf 'Supervisor log %s/log\n' "$logdir"
