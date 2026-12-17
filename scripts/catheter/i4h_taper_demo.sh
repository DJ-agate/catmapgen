#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
upstream="${I4H_TUTORIALS_DIR:-$HOME/projects/i4h-tutorials-upstream}"
image="${ISAAC_CONTAINER:-$HOME/i4h-v071/isaac-lab_2.3.2.sif}"
commit=6232f84e5c6878f5df3012b97172d6a64015ae5f
[[ "$(git -C "$upstream" rev-parse HEAD)" == "$commit" ]] || {
    echo "Expected i4h-tutorials commit $commit" >&2
    exit 1
}
[[ -z "$(git -C "$upstream" status --porcelain --untracked-files=no)" ]] || {
    echo "Expected a clean solver source checkout" >&2
    exit 1
}
out="${2:-$HOME/projects/catheter-solver-demo}"
solver_src="$upstream/catheter-vasculature-solver/src"
case "${1:-simulate}" in
    simulate|check-clearance|branch)
        script="$root/scripts/catheter/run_i4h_taper.py"
        argv=(--out "$out")
        if [[ "${1:-simulate}" == branch ]]; then
      script="$root/scripts/catheter/run_i4h_branch.py"
      argv=(--out "$out" --mesh "$out/junction.npz" "${@:3}")
    elif [[ "${1:-simulate}" == check-clearance ]]; then
            script="$root/scripts/catheter/check_i4h_taper_clearance.py"
            argv=()
        fi
        exec env -u LD_PRELOAD apptainer exec --nv --env LD_PRELOAD= "$image" bash -c '
            usd=(/isaac-sim/extscache/omni.usd.libs-*)
            export PYTHONPATH="$1:${usd[0]}"
            export LD_LIBRARY_PATH="${usd[0]}/bin:${LD_LIBRARY_PATH:-}"
            shift
            exec /isaac-sim/python.sh -u "$@"
        ' run-i4h "$solver_src" "$script" "${argv[@]}"
        ;;
    render)
        exec env -u LD_PRELOAD apptainer exec --nv --writable-tmpfs \
            --bind /tmp/.X11-unix:/tmp/.X11-unix --env "DISPLAY=$DISPLAY" \
            --env LD_PRELOAD= --env "PYTHONPATH=$solver_src" "$image" \
            /isaac-sim/python.sh "$root/scripts/catheter/run_i4h_taper.py" --render --out "$out"
        ;;
    *)
        echo "Usage: $0 {simulate|check-clearance|render|branch} [absolute output directory]" >&2
        exit 2
        ;;
esac
