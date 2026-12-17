#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${ROOT}/environment/i4h-catheter.sif"
DEF="${ROOT}/environment/i4h-python.def"

command -v apptainer >/dev/null 2>&1 || {
    echo "ERROR: Apptainer is not available."
    exit 1
}

[[ -f "${DEF}" ]] || {
    echo "ERROR: Missing definition file: ${DEF}"
    exit 1
}

[[ -d "${ROOT}/catheter-vasculature-solver" ]] || {
    echo "ERROR: catheter-vasculature-solver directory is missing."
    exit 1
}

[[ -f "${ROOT}/environment/requirements.txt" ]] || {
    echo "ERROR: requirements.txt is missing."
    exit 1
}

cd "${ROOT}"

echo "Building i4h catheter environment..."
echo "Definition: ${DEF}"
echo "Output: ${IMAGE}"

apptainer build --fakeroot "${IMAGE}" "${DEF}"

echo "Build complete: ${IMAGE}"
