#!/usr/bin/env bash
set -euo pipefail
cd __COT_PRIVATE_TEXT_00000__
nohup .venv/bin/python -u research/terminal_action_diagnostic_20261022/launch.py > research/terminal_action_diagnostic_20261022/launcher_current.log 2>&1 < /dev/null &
echo "Frozen diagnostics launcher PID: $!"
