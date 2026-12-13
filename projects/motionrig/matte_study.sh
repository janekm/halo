#!/usr/bin/env bash
# Follow rig_study.sh on the same source and output. Supply PIS and TOKENRIG paths.
set -euo pipefail
source projects/motionrig/rig_environment.sh
out=$(cd "${2:?Completed rig_study.sh destination required}" && pwd)
upstream=$(cd "${PIS:?PIS checkout required}" && pwd)
export PYTHONPATH="$entry:$upstream:$upstream/scripts${PYTHONPATH:+:$PYTHONPATH}"
test -f "$out/validation/selection.json"
test -f "$out/test/freeze.jsonl"
mkdir "$out/matte"

measure_films() {
    local group="$1" index="$2" prior="$3" folder="$4" stage
    shift 4
    for stage in render freeze evaluate report; do
        python -m projects.motionrig.matte_study "$stage" --group "$group" --index "$index" \
            --predictions "$prior" --output "$out/matte/$folder" --workers "$workers" --source "$source_dir" "$@"
    done
}

measure_films unseen "$out/bare/geometry.jsonl" "$out/unseen" unseen
measure_films test "$out/official/geometry.jsonl" "$out/test" test
python -m projects.motionrig.rig_selection --source "$source_dir" --output "$out/confirm-bare" \
    --workers "$workers" --confirmation
index="$out/confirm-bare/geometry.jsonl"
for seed in 42 43; do
    predict_rigs "$out/confirm-bare/confirmation" "$out/confirm-$seed" "$seed"
    python -m projects.motionrig.prior_study freeze --index "$index" --group confirmation --source "$source_dir" \
        --models "$out/models" --selection "$out/validation/selection.json" --rigs "$out/confirm-$seed" \
        --output "$out/initial-$seed" --workers "$workers" --seed "$seed"
    if [[ $seed == 42 ]]; then
        measure_films confirmation "$index" "$out/initial-$seed" confirmation
    else
        measure_films confirmation "$index" "$out/initial-$seed" seed43 --repeat
        cmp "$out/matte/confirmation/input.jsonl" "$out/matte/seed43/input.jsonl"
    fi
done
