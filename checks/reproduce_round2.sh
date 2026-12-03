#!/usr/bin/env bash
set -euo pipefail
candidate=$(cd "$(dirname "$0")/.." && pwd)
export LEGACY_ROOT=${LEGACY_ROOT:-$(dirname "$candidate")}
export RL_ROOT=${RL_ROOT:-"$(dirname "$LEGACY_ROOT")/cot-n16-rloo-pilot-20261125"}
export PYTHON=${PYTHON:-"$LEGACY_ROOT/.venv/bin/python"}
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export GIT_OPTIONAL_LOCKS=0 WANDB_MODE=disabled PYTHONHASHSEED=0
out=${1:?supply a new result directory}
mkdir "$out"
out=$(cd "$out" && pwd)
cd "$candidate"
"$PYTHON" -m pytest -o addopts= -q -p no:cacheprovider tests > "$out/regression.log"
"$PYTHON" checks/compare_training.py --legacy-src "$LEGACY_ROOT/src" > "$out/training.json"
for name in grpo_objective grpo_repeat; do
    "$PYTHON" checks/verify_grpo_objective.py > "$out/$name.json"
done
for name in n80 n80_repeat; do
    bash checks/round2_panels.sh "$out/$name"
done
bash checks/round2_frontier.sh "$out/frontier"
run="$LEGACY_ROOT/outputs/dfs_n64_short300k_20261122/hard/dfs_state/L6/s0/large"
"$PYTHON" checks/compare_checkpoint.py --legacy-src "$LEGACY_ROOT/src" --config "$run/resolved_config.yaml" \
    --checkpoint "$run/checkpoints/milestone_00300000.pt" --data "$LEGACY_ROOT/data/n64_short_v1/hard_n80_large" \
    --panel-seed 20261202 --per-class 6 --max-new-tokens 1 > "$out/budget_one.json"
arm="$RL_ROOT/outputs/frontier_outcome_grpo_50k/L6_explicit"
args=(--checkpoint "$arm/grpo_50000.pt" --data "$LEGACY_ROOT/data/n64_short_v1/hard_n16_large" --archived "$arm/test_n16_50000.json")
mkdir "$out/precision"
for settings in fp32_cached bf16_full bf16_cached; do
    opt=()
    if [[ $settings == *_cached ]]; then opt+=(--cached); fi
    "$PYTHON" checks/compare_frontier.py "${args[@]}" --legacy "$RL_ROOT" --depth 6 --protocol explicit \
        --panel-seed 20261202 --per-class 12 --precision "${settings%_*}" "${opt[@]}" > "$out/precision/$settings.json"
done
for version in candidate legacy; do
    opt=()
    if [[ $version == legacy ]]; then opt+=(--legacy "$RL_ROOT"); fi
    "$PYTHON" checks/replay_frontier_batch.py "${args[@]}" --panel "$out/frontier/explicit_50000.json" \
        "${opt[@]}" > "$out/precision/historical_batches_$version.json"
done
"$PYTHON" checks/summarize_round2.py "$out" --legacy "$LEGACY_ROOT" --rl "$RL_ROOT" > "$out/summary.json"
cat "$out/summary.json"
