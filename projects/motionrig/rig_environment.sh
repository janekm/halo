#!/usr/bin/env bash
entry=$(pwd)
source_dir=$(cd "${1:?RigNet source folder required}" && pwd)
specialist=$(cd "${TOKENRIG:?TokenRig environment required}" && pwd)
test -x "$specialist/.venv/bin/python"
test -f "$entry/projects/motionrig/run_tokenrig.py"
workers=${WORKERS:-10}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

predict_rigs() (
    cd "$specialist"
    # The upstream Blender service binds a fixed localhost port.
    exec 9< "$specialist"
    flock -n 9 || { echo "TokenRig is already active in $specialist" >&2; exit 1; }
    PYTHONPATH="$specialist" TOKENIZERS_PARALLELISM=false .venv/bin/python "$entry/projects/motionrig/run_tokenrig.py" \
        --input "$1" --output "$2" --seeds "$3" --postprocess
)
