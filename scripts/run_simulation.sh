#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${ROOT}/environment/i4h-catheter.sif"
WORKFLOW="${ROOT}/project_workflows/interactive_catheter_slang_viewport.py"

if [[ ! -f "${IMAGE}" ]]; then
    echo "ERROR: Environment image not found."
    echo "Run: bash scripts/setup_environment.sh"
    exit 1
fi

if [[ $# -lt 1 ]]; then
    echo "Usage: bash scripts/run_simulation.sh /path/to/patient_data [workflow options]"
    exit 1
fi

CT_DIR="$(realpath "$1")"
shift

for f in mu_volume.npy metadata.json; do
    if [[ ! -f "${CT_DIR}/${f}" ]]; then
        echo "ERROR: Missing ${CT_DIR}/${f}"
        exit 1
    fi
done

if [[ -z "${DISPLAY:-}" ]]; then
    echo "ERROR: DISPLAY is not set. X11 graphical session required."
    exit 1
fi

ARGS=(exec --nv
    --bind "${ROOT}:${ROOT}"
    --bind "${CT_DIR}:${CT_DIR}"
    --env "DISPLAY=${DISPLAY}"
    --env "QT_QPA_PLATFORM=xcb"
    --env "QT_X11_NO_MITSHM=1"
)

if [[ -d /tmp/.X11-unix ]]; then
    ARGS+=(--bind /tmp/.X11-unix:/tmp/.X11-unix)
fi

if [[ -n "${XAUTHORITY:-}" && -f "${XAUTHORITY}" ]]; then
    ARGS+=(--bind "${XAUTHORITY}:${XAUTHORITY}")
    ARGS+=(--env "XAUTHORITY=${XAUTHORITY}")
fi

exec apptainer "${ARGS[@]}" \
    "${IMAGE}" \
    /opt/i4h/venv/bin/python "${WORKFLOW}" \
    --ct-dir "${CT_DIR}" \
    --vessel-source real \
    --insertion-axis straight \
    --collision-mode sdf \
    "$@"
