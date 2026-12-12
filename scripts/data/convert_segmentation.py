#!/usr/bin/env python3
"""Convert a NIfTI vessel segmentation into the .npy mask the simulation reads.

Label numbers are kept. The simulation treats every value above 0 as vessel.
"""

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = REPO_ROOT / "Case_08" / "simplified_Right_ICA.nii.gz"
DEFAULT_OUTPUT = REPO_ROOT / "patient_data" / "case008_rica" / "vessel_mask.npy"


def load_labels_zyx(path: Path) -> np.ndarray:
    """Load a NIfTI segmentation as a (Z, Y, X) array of label numbers."""
    labels_xyz = np.asarray(nib.load(path).dataobj)  # nibabel gives X, Y, Z

    if labels_xyz.ndim != 3:
        raise ValueError(f"Expected a 3D segmentation, got shape {labels_xyz.shape}")

    labels_uint8 = labels_xyz.astype(np.uint8)
    if not np.array_equal(labels_uint8, labels_xyz):
        raise ValueError("Labels must be whole numbers from 0 to 255")
    if not labels_uint8.any():
        raise ValueError("Segmentation is empty (every voxel is 0)")

    return labels_uint8.transpose(2, 1, 0)  # the simulation expects Z, Y, X


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="NIfTI segmentation (default: %(default)s)")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help=".npy file to write (default: %(default)s)")
    args = parser.parse_args()

    if args.output.suffix != ".npy":
        parser.error("--output must be a .npy file")

    segmentation_array = load_labels_zyx(args.input)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, labels)

    print(f"Saved {args.output}")
    print(f"Shape (Z, Y, X): {labels.shape}")
    for label, count in zip(*np.unique(labels, return_counts=True)):
        if label:
            print(f"  label {label}: {count} voxels")


if __name__ == "__main__":
    main()
