#!/usr/bin/env bash
# Run from the project root on an MSI GPU desktop. The explicit output
# directory must be new so earlier measurements cannot be overwritten.
set -euo pipefail
cd "$(dirname "$0")/../.."
work=${1:?Usage: bash scripts/catheter/reproduce_ica.sh NEW_OUTPUT_FOLDER [--capture]}
mkdir "$work"
work=$(realpath "$work")
sc=scripts/catheter
mask=Case_08/simplified_Right_ICA.nii.gz
test -s "$mask"
test -f catheter-vasculature-solver/src/catheter_vasculature_solver/xcath_rod_solver.py
python "$sc/prepare_ica.py" "$mask" "$work/ica-input"
run_ica() {
    local stride=$1 name=$2
    shift 2
    bash "$sc/sweep_python.sh" "$sc/run_ica.py" "$work/ica-input/ica$stride.npz" "$work/ica-$name" "$@"
}
run_ica 1 native
run_ica 2 coarse
run_ica 1 free --pilot --limit 0
run_ica 1 double --pilot --limit 0.2
run_ica 1 refine --pilot --iterations 32
python "$sc/plot_ica.py" "$work"
bash "$sc/sweep_python.sh" "$sc/export_ica.py" "$work"
if [[ ${2:-} == --capture ]]; then
    # RTX needs a writable Kit cache. The solver-only launcher uses a read-only image.
    : "${DISPLAY:?Capture requires a graphical session}"
    env -u LD_PRELOAD apptainer exec --nv --writable-tmpfs \
        --bind /tmp/.X11-unix:/tmp/.X11-unix --env DISPLAY="$DISPLAY" --env LD_PRELOAD= \
        "${ISAAC_CONTAINER:-$HOME/i4h-v071/isaac-lab_2.3.2.sif}" /isaac-sim/python.sh -u \
        "$sc/capture_ica.py" "$work/ica-comparison.usdc"
    for frame in start middle end; do
        test -s "$work/ica-comparison_$frame.png"
    done
fi
echo "Results: $work"
