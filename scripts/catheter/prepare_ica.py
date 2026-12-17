"""Convert Ethan's right ICA volume into a contact surface and a closed audit surface."""
import argparse
import hashlib
from pathlib import Path

import nibabel as nib
import numpy as np
from skimage.measure import marching_cubes


def build(source, dest):
    image = nib.as_closest_canonical(nib.load(source))
    labels = np.asarray(image.dataobj)
    affine = image.affine
    if labels.ndim != 3 or not np.allclose(affine[:3, :3], np.diag(affine.diagonal()[:3])):
        raise ValueError("Expected an axis-aligned Case 8 RAS volume")
    if not np.array_equal(np.unique(labels), [0, 4, 5, 11, 13, 17, 18, 35]):
        raise ValueError("Check segmentation and labels before changing the case")
    # 35 is C1-C5. Use a single full-resolution entry for both stride settings.
    inlet = np.argwhere(labels[:, :, 0] == 35)
    if not len(inlet):
        raise ValueError("No inferior ICA opening")
    origin = nib.affines.apply_affine(affine, [*inlet.mean(0), 0]) / 1000
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    dest.mkdir(parents=True, exist_ok=True)
    for stride in (1, 2):
        # Match the viewport's striding, including the sampling phase.
        mask = labels[::stride, ::stride, ::stride] > 0
        # Extend the first slice inferiorly. This prevents the artificial cap
        # from determining clearance at entry, including during ray checks.
        a = np.pad(mask, ((0, 0), (0, 0), (4, 0)), mode="edge")
        v, faces, _, _ = marching_cubes(np.pad(a.astype('f'), 1), 0.5,
                                         allow_degenerate=False)
        v = nib.affines.apply_affine(affine, (v - [1, 1, 5]) * stride) / 1000
        # Use outward triangle normals in Warp regardless of library version.
        v0, v1, v2 = (v[faces[:, j]] - origin for j in range(3))
        if (np.cross(v1, v2) * v0).sum() < 0:
            faces = faces[:, ::-1].copy()
        # Only the closed mesh includes the temporary extension.
        keep = v[faces, 2].min(axis=1) >= origin[2] - 1e-9
        path = dest / f"ica{stride}.npz"
        np.savez_compressed(path, vertices_m=v, faces=faces[keep], faces_closed=faces,
                            origin=origin, spacing_mm=affine.diagonal()[:3]*stride,
                            stride=stride, source_hash=source_hash)
        print(path, "origin mm", origin*1000, "triangles", keep.sum(), "voxels", mask.sum())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    build(args.source, args.dest)
