#!/usr/bin/env bash
# Reproduce the auxiliary mesh-only study, including independent TokenRig generations.
# Usage: TOKENRIG=/path/to/SkinTokens bash projects/motionrig/rig_study.sh /path/to/rignet /new/output
set -euo pipefail
entry=$(pwd)
source_dir=$(cd "${1:?RigNet source folder required}" && pwd)
specialist=$(cd "${TOKENRIG:?TokenRig environment required}" && pwd)
test -x "$specialist/.venv/bin/python"
test -f "$entry/projects/motionrig/run_tokenrig.py"
mkdir "${2:?New destination required}"
out=$(cd "$2" && pwd)
workers=${WORKERS:-10}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

predict_rigs() (
    cd "$specialist"
    PYTHONPATH="$specialist" TOKENIZERS_PARALLELISM=false .venv/bin/python "$entry/projects/motionrig/run_tokenrig.py" \
        --input "$1" --output "$2" --seeds "$3" --postprocess
)

python -m projects.motionrig.rig_selection --source "$source_dir" --output "$out/bare" --workers "$workers"
index="$out/bare/geometry.jsonl"
base=(--source "$source_dir" --workers "$workers")
for group in train validation unseen; do
    predict_rigs "$out/bare/$group" "$out/pred-$group" 42
done
python -m projects.motionrig.rig_targets "${base[@]}" --rigs "$out/pred-train" \
    --index "$index" --output "$out/labels"
OMP_NUM_THREADS=5 MKL_NUM_THREADS=5 python -m projects.motionrig.train_prior \
    --inputs "$out/labels" --index "$index" --output "$out/models" --device cpu
python -m projects.motionrig.prior_study validate "${base[@]}" --index "$index" \
    --rigs "$out/pred-validation" --models "$out/models" --output "$out/validation" --group validation

measure_rigs() {
    local group="$1" manifest="$2" predictions="$3" seed="$4" folder="$5"
    for stage in freeze evaluate report; do
        python -m projects.motionrig.prior_study "$stage" "${base[@]}" --index "$manifest" \
            --rigs "$predictions" --models "$out/models" --output "$folder" --group "$group" \
            --selection "$out/validation/selection.json" --seed "$seed"
    done
}

measure_rigs unseen "$index" "$out/pred-unseen" 42 "$out/unseen"
python -m projects.motionrig.rignet_mesh --source "$source_dir" --output "$out/official"
predict_rigs "$out/official/test" "$out/pred-test" 42
measure_rigs test "$out/official/geometry.jsonl" "$out/pred-test" 42 "$out/test"
for seed in 43 44; do
    predict_rigs "$out/bare/unseen" "$out/pred-$seed" "$seed"
    measure_rigs unseen "$index" "$out/pred-$seed" "$seed" "$out/s$seed"
done
python -m projects.motionrig.prior_repeats --inputs "$out/unseen" "$out/s43" "$out/s44" \
    --index "$index" --output "$out/repeat.json"
