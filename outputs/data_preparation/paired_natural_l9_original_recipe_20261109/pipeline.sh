#!/usr/bin/env bash
set -euo pipefail
source_config=$1
donor=$2
name=$3
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCHINDUCTOR_COMPILE_THREADS=2
printf '%s\n' "TRAIN 9-layer 200k donor"
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -u -m cot_navigation.cli train --config "$source_config" --set model.layers=9 --set "output_dir=$donor" --set tracking.mode=disabled
.venv/bin/python - "$donor" <<'PY'
from pathlib import Path
import sys
from cot_navigation.training.checkpoint import load_checkpoint
p=Path(sys.argv[1])/'checkpoints'
steps=[load_checkpoint(p/n,map_location='cpu')['step'] for n in ('best.pt','latest.pt')]
assert 0<steps[0]<=steps[1]==200000,steps
print('Verified donor checkpoint steps',steps)
PY
printf '%s\n' "MINE original explicit rules on six scales"
.venv/bin/python -u studies/paired_natural_pool/run.py --name "$name" --donor-run "$donor" --execute
