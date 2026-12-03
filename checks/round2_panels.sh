#!/usr/bin/env bash
set -euo pipefail
candidate=$(cd "$(dirname "$0")/.." && pwd)
legacy=${LEGACY_ROOT:-$(dirname "$candidate")}
python=${PYTHON:-"$legacy/.venv/bin/python"}
out=${1:?supply an output directory}
mkdir -p "$out"
for protocol in dfs_nodes dfs_state dfs_nodes_backtrack bfs_nodes bfs_nodes_expand bfs_state; do
    case "$protocol" in
        dfs_nodes|dfs_state) family=dfs_n64_short300k_20261122 ;;
        dfs_nodes_backtrack) family=dfs_node_backtrack_20261127 ;;
        bfs_*) family=bfs_n64_20261129 ;;
    esac
    run="$legacy/outputs/$family/hard/$protocol/L6/s0/large"
    temp=$(mktemp "$out/.panel.XXXXXX")
    nice -n 10 "$python" "$candidate/checks/compare_checkpoint.py" \
        --legacy-src "$legacy/src" --data "$legacy/data/n64_short_v1/hard_n80_large" \
        --config "$run/resolved_config.yaml" --checkpoint "$run/checkpoints/milestone_00300000.pt" \
        --panel-seed 20261202 --per-class 6 > "$temp"
    mv "$temp" "$out/$protocol.json"
    echo "$protocol completed"
done
