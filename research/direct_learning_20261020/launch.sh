#!/usr/bin/env bash
set -euo pipefail
ROOT=__COT_PRIVATE_TEXT_00000__
STUDY="$ROOT/research/direct_learning_20261020"
cd "$ROOT"
mkdir -p "$STUDY/runs/direct_learning_20261020_v1"
nohup "$ROOT/.venv/bin/python" -u "$STUDY/launch.py" \
  > "$STUDY/runs/direct_learning_20261020_v1/launcher.log" 2>&1 < /dev/null &
echo "Launcher PID: $!"
echo "Log: $STUDY/runs/direct_learning_20261020_v1/launcher.log"
