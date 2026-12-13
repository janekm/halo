#!/usr/bin/env bash
# Compare the same pinned base with and without a MotionRig adapter.
set -euo pipefail

if [[ $# -ne 3 ]]; then
    echo "Usage: bash projects/motionrig/eval_pair.sh DATASET ADAPTER OUTPUT_DIR" >&2
    exit 2
fi

dataset=$1
adapter=$2
output=$3
mkdir -p "$output"
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}."

common=(
    --model meta-models/Muse-Glimmer-30B
    --revision 1297fd7dfeac4598948a5d15886968435c81c2b7
    --dataset "$dataset"
    --split test
    --seeds 42 43 44
    --batch-size 8
    --max-new-tokens 2600
    --temperature 0.2
)
python -m projects.motionrig.eval_motionrig "${common[@]}" \
    --out "$output/base.json" --save-preds "$output/base-predictions.jsonl"
python -m projects.motionrig.eval_motionrig "${common[@]}" --adapter "$adapter" \
    --out "$output/sft.json" --save-preds "$output/sft-predictions.jsonl"
