#!/bin/bash
# Survives the Cursor terminal closing. If the in-progress run is still
# alive, wait for it. If it exits before the report is written, start a
# fresh run.py, which continues from the saved checkpoints.
set -u
ROOT="/mnt/ningxuefei/yangshuo/cot-navigation-unified"
STUDY="$ROOT/studies/dfs_nodes_depth_probe_20261105"
WATCH_PID="${1:-122894}"
echo "$$ watcher start $(date -Is) watching $WATCH_PID" >> "$STUDY/detach.log"
echo "$$" > "$STUDY/detach.pid"
while kill -0 "$WATCH_PID" 2>/dev/null; do
  sleep 30
done
echo "$$ watched pid exited $(date -Is)" >> "$STUDY/detach.log"
if grep -q "report and compare.html written" "$STUDY/run.log"; then
  echo "$$ report already written; not restarting" >> "$STUDY/detach.log"
  exit 0
fi
echo "$$ resuming run.py $(date -Is)" >> "$STUDY/detach.log"
cd "$ROOT"
export PYTHONPATH=src
exec "$ROOT/.venv/bin/python" "$STUDY/run.py" >> "$STUDY/detach.log" 2>&1
