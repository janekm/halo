#!/usr/bin/env bash
# Given prepared native actions and frozen starting rigs, score calibration and camera-only posing separately.
set -euo pipefail
source_dir=$(cd "${1:?Prepared action folder required}" && pwd)
previous=$(cd "${2:?Frozen initial rigs required}" && pwd)
mkdir "${3:?New output folder required}"
out=$(cd "$3" && pwd)
workers=${WORKERS:-10}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
for stage in render freeze evaluate report; do
    python -m projects.motionrig.matte_transfer "$stage" --previous "$previous" --data "$source_dir" \
        --output "$out/calibration" --workers "$workers"
done
common=(--previous "$out/calibration" --source "$source_dir" --workers "$workers")
for stage in freeze evaluate report; do
    python -m projects.motionrig.matte_motion "$stage" "${common[@]}" --output "$out/direct"
done
for stage in freeze evaluate report; do
    python -m projects.motionrig.registration_study "$stage" "${common[@]}" --guided \
        --control "$out/direct" --output "$out/guided"
done
