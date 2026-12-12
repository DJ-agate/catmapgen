#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
export SOLVER_SRC="$PWD/catheter-vasculature-solver/src"
exec env -u LD_PRELOAD apptainer exec --nv --env LD_PRELOAD= "${ISAAC_CONTAINER:-$HOME/i4h-v071/isaac-lab_2.3.2.sif}" bash -c '
    usd=(/isaac-sim/extscache/omni.usd.libs-*)
    export PYTHONPATH="$SOLVER_SRC:${usd[0]}"
    export LD_LIBRARY_PATH="${usd[0]}/bin:${LD_LIBRARY_PATH:-}"
    exec /isaac-sim/python.sh -u "$@"
' sensitivity "$@"
