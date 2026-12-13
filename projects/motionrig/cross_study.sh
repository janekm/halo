#!/usr/bin/env bash
# Usage: TOKENRIG=/path/to/SkinTokens bash projects/motionrig/cross_study.sh /cache /new/output
set -euo pipefail
mkdir -p "${1:?GLB cache directory required}"
source projects/motionrig/rig_environment.sh
out=${2:?New destination required}
export TOKENIZERS_PARALLELISM=false

python -m projects.motionrig.cross_inputs prepare "$out" --cache "$source_dir" --workers "$workers"
out=$(cd "$out" && pwd)
for label in sft base; do
    python -m projects.motionrig.cross_inputs "$label" "$out" --adapter "${ADAPTER:-janekm/motionrig-glimmer-30b-sft}"
done
predict_rigs "$out/bare" "$out/voxel" 42

compare_actions() {
    local target="$1" stage
    shift
    for stage in calibrate score; do
        python -m projects.motionrig.cross_action "$stage" --source "$out" --output "$out/$target" \
            --workers "$workers" "$@"
    done
    python -m projects.motionrig.cross_report "$out/$target"
}

compare_actions fitted
compare_actions sensitivity --contract-short
