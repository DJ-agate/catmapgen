#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DATA_DIR="${TOPCOW_DIR:-${ROOT}/datasets/topcow}"
ARCHIVE="${DATA_DIR}/TopCoW2024_Data_Release.zip"
CASE_DIR="${DATA_DIR}/case008"

URL="https://zenodo.org/records/15692630/files/TopCoW2024_Data_Release.zip?download=1"
EXPECTED_MD5="d248a932166316c6c906644b22296d6c"

mkdir -p "${DATA_DIR}" "${CASE_DIR}"

if [[ ! -f "${ARCHIVE}" ]]; then
    echo "Downloading TopCoW 2024 dataset (approximately 10.5 GB)..."
    curl -L --fail --retry 5 --continue-at - \
        "${URL}" -o "${ARCHIVE}"
fi

echo "Verifying archive..."
echo "${EXPECTED_MD5}  ${ARCHIVE}" | md5sum -c -

echo "Extracting Patient 008 CTA and segmentation..."

unzip -oj "${ARCHIVE}" \
    '*/imagesTr/topcow_ct_008_0000.nii.gz' \
    '*/cow_seg_labelsTr/topcow_ct_008.nii.gz' \
    -d "${CASE_DIR}"

IMAGE="$(find "${CASE_DIR}" -name 'topcow_ct_008_0000.nii.gz' -print -quit)"
SEG="$(find "${CASE_DIR}" -name 'topcow_ct_008.nii.gz' -print -quit)"

[[ -n "${IMAGE}" && -n "${SEG}" ]] || {
    echo "ERROR: Patient 008 CTA image or segmentation not found."
    exit 1
}

echo "Patient 008 downloaded successfully."
echo "CTA: ${IMAGE}"
echo "Segmentation: ${SEG}"
