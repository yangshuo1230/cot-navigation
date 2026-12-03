#!/usr/bin/env bash
set -euo pipefail
candidate=$(cd "$(dirname "$0")/.." && pwd)
legacy=${LEGACY_ROOT:-$(dirname "$candidate")}
rl=${RL_ROOT:-"$(dirname "$legacy")/cot-n16-rloo-pilot-20261125"}
python=${PYTHON:-"$legacy/.venv/bin/python"}
out=${1:?supply an output directory}
mkdir -p "$out"
for protocol in implicit explicit; do
    arm=L6_$protocol
    work="$rl/outputs/frontier_outcome_grpo_50k/$arm"
    for step in 00000 50000; do
        checkpoint="$work/grpo_50000.pt"
        if [[ $step == 00000 ]]; then
            checkpoint="$rl/outputs/n16_paired_frontier_sft_40k/$arm/milestone_40000.pt"
        fi
        temp=$(mktemp "$out/.frontier.XXXXXX")
        nice -n 10 "$python" "$candidate/checks/compare_frontier.py" --legacy "$rl" \
            --checkpoint "$checkpoint" --data "$legacy/data/n64_short_v1/hard_n16_large" \
            --depth 6 --protocol "$protocol" --per-class 12 --panel-seed 20261202 \
            --archived "$work/test_n16_$step.json" >"$temp"
        mv "$temp" "$out/${protocol}_$step.json"
        echo "$protocol $step completed"
    done
done
