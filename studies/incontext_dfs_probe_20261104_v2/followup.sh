#!/bin/bash
# Survives closing Cursor. Waits for the current v2 probe, resumes only if it
# died with metrics missing, then rewrites REPORT.md with the on-disk reporter.
set -u
cd /mnt/ningxuefei/yangshuo/cot-navigation-unified
OUT=studies/incontext_dfs_probe_20261104_v2
PID=4050471
echo "=== detached followup $(date -Is) waiting for $PID ==="
while [ -d /proc/$PID ]; do
  sleep 60
done
echo "pid $PID exited $(date -Is)"
missing=0
for n in n16 n24 n32 n36 n64 n100 deep wide larger; do
  if [ ! -s "$OUT/metrics/$n.json" ]; then
    echo "missing $n"
    missing=1
  fi
done
if [ "$missing" = 1 ]; then
  running=0
  for d in /proc/[0-9]*; do
    exe=$(readlink "$d/exe" 2>/dev/null || true)
    case "$exe" in
      *python*)
        cmd=$(tr '\0' ' ' < "$d/cmdline" 2>/dev/null || true)
        case "$cmd" in
          *-m*cot_navigation.analysis.dfs_probe.run*) running=1 ;;
        esac
        ;;
    esac
  done
  if [ "$running" = 1 ]; then
    echo "another probe is running; not starting a second one"
  else
    echo "resuming probe $(date -Is)"
    CUDA_VISIBLE_DEVICES=0 .venv/bin/python -u -m cot_navigation.analysis.dfs_probe.run >> "$OUT/run.log" 2>&1
    echo "resume exit $? $(date -Is)"
  fi
fi
echo "report $(date -Is)"
CUDA_VISIBLE_DEVICES= .venv/bin/python -u -m cot_navigation.analysis.dfs_probe.run --stage report
echo "report exit $? $(date -Is)"
