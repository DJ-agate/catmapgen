#!/usr/bin/env python3
"""Convert a NIfTI CT and its vessel segmentation into the files the simulation reads.

Writes the .npy mask, plus mu_volume.npy (the CT as X-ray attenuation) and
metadata.json (voxel spacing and origin) in the same folder.

Label numbers are kept. The simulation treats every value above 0 as vessel.
"""

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = REPO_ROOT / "Case_08" / "simplified_Right_ICA.nii.gz"
DEFAULT_CT = REPO_ROOT / "Case_08" / "topcow_ct_008_0000.nii.gz"
DEFAULT_OUTPUT = REPO_ROOT / "patient_data" / "case008_rica" / "vessel_mask.npy"


def load_segmentation_and_convert(path: Path) -> tuple[np.ndarray, dict]:
    """Load a NIfTI segmentation as a (Z, Y, X) label array and its metadata."""
    img = nib.load(path)
    labels_xyz = np.asarray(img.dataobj)  # nibabel gives X, Y, Z

    if labels_xyz.ndim != 3:
        raise ValueError(f"Expected a 3D segmentation, got shape {labels_xyz.shape}")

    labels_uint8 = labels_xyz.astype(np.uint8)
    if not np.array_equal(labels_uint8, labels_xyz):
        raise ValueError("Labels must be whole numbers from 0 to 255")
    if not labels_uint8.any():
        raise ValueError("Segmentation is empty (every voxel is 0)")

    # float() because json cannot write NumPy numbers
    spacing_xyz = [float(v) for v in img.header.get_zooms()]
    origin_xyz = [float(v) for v in img.affine[:3, 3]]
    metadata = {
        "spacing_zyx_mm": spacing_xyz[::-1],
        "origin_xyz_mm": origin_xyz,
    }

    return labels_uint8.transpose(2, 1, 0), metadata  # the simulation expects Z, Y, X


def load_ct_and_convert_to_mu(ct_path: Path, segmentation_path: Path) -> np.ndarray:
    """Load a NIfTI CT as a (Z, Y, X) array of X-ray attenuation (mu) values."""
    ct = nib.load(ct_path)
    segmentation = nib.load(segmentation_path)

    if ct.shape != segmentation.shape:
        raise ValueError(f"CT shape {ct.shape} does not match segmentation shape {segmentation.shape}")
    if not np.allclose(ct.affine, segmentation.affine, atol=1e-3):
        raise ValueError("CT and segmentation have different spacing, position or orientation")

    hu_xyz = ct.get_fdata(dtype=np.float32)

    # Same mapping as NVIDIA's vdt-preprocess-ct: -1000 HU -> 0, 3000 HU -> 0.02 per mm
    mu_xyz = (np.clip(hu_xyz, -1000.0, 3000.0) + 1000.0) / 4000.0 * 0.02

    return mu_xyz.astype(np.float32).transpose(2, 1, 0)  # the simulation expects Z, Y, X


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="NIfTI segmentation (default: %(default)s)")
    parser.add_argument("--ct", type=Path, default=DEFAULT_CT, help="NIfTI CT the segmentation was made from (default: %(default)s)")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help=".npy file to write (default: %(default)s)")
    args = parser.parse_args()

    if args.output.suffix != ".npy":
        parser.error("--output must be a .npy file")

    segmentation_array, metadata = load_segmentation_and_convert(args.input)
    mu_volume = load_ct_and_convert_to_mu(args.ct, args.input)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, segmentation_array)

    mu_path = args.output.parent / "mu_volume.npy"
    np.save(mu_path, mu_volume)

    metadata_path = args.output.parent / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    print(f"Saved {args.output}")
    print(f"Saved {mu_path}")
    print(f"Saved {metadata_path}")
    print(f"Shape (Z, Y, X): {segmentation_array.shape}")
    for label, count in zip(*np.unique(segmentation_array, return_counts=True)):
        if label:
            print(f"  label {label}: {count} voxels")


if __name__ == "__main__":
    main()
