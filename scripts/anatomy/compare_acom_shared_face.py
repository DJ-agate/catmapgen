import nibabel as nib
import numpy as np
import trimesh

from pathlib import Path
from skimage.measure import marching_cubes

ROOT = Path.home() / "catmapgen"
DATA = Path.home() / "datasets/topcow/case008"

img = nib.load(str(DATA / "topcow_ct_008.nii.gz"))
data = np.asarray(img.dataobj)
mask = data == 10

coords = np.argwhere(mask)
lo = coords.min(axis=0)
hi = coords.max(axis=0) + 1

crop_lo = np.maximum(lo - 1, 0)
crop_hi = np.minimum(hi + 1, data.shape)

slices = tuple(
    slice(crop_lo[i], crop_hi[i]) for i in range(3)
)

volume = mask[slices].astype(np.uint8)
spacing = np.asarray(img.header.get_zooms()[:3])

# Convert RAS mesh vertices back to voxel coordinates
inverse_affine = np.linalg.inv(img.affine)

PLANE_X = 145.0
TOL = 1e-7

def plane_intersections(mesh):
    vertices = nib.affines.apply_affine(
        inverse_affine, mesh.vertices
    )
    segments = []

    for face in mesh.faces:
        tri = vertices[face]
        points = []

        for a, b in [(0, 1), (1, 2), (2, 0)]:
            p = tri[a]
            q = tri[b]

            da = p[0] - PLANE_X
            db = q[0] - PLANE_X

            if abs(da) < TOL and abs(db) < TOL:
                continue

            if abs(da) < TOL:
                points.append(p)
            elif abs(db) < TOL:
                points.append(q)
            elif da * db < 0:
                t = -da / (db - da)
                points.append(p + t * (q - p))

        unique = []
        for p in points:
            if not any(np.linalg.norm(p - q) < 1e-6 for q in unique):
                unique.append(p)

        if len(unique) == 2:
            p, q = unique

            # Keep only intersections inside the checkerboard square
            midpoint = (p + q) / 2

            if (
                128 - 1e-5 <= midpoint[1] <= 129 + 1e-5
                and 73 - 1e-5 <= midpoint[2] <= 74 + 1e-5
            ):
                segments.append((p, q))

    return segments


for method in ["lewiner", "lorensen"]:
    v, f, _, _ = marching_cubes(
        volume,
        level=0.5,
        spacing=tuple(spacing),
        method=method,
        allow_degenerate=False
    )

    voxel_vertices = v / spacing + crop_lo
    world_vertices = nib.affines.apply_affine(
        img.affine, voxel_vertices
    )

    mesh = trimesh.Trimesh(
        vertices=world_vertices,
        faces=f,
        process=True
    )

    segments = plane_intersections(mesh)

    print("\n" + "=" * 45)
    print("METHOD:", method.upper())
    print("=" * 45)
    print("Intersection segments:", len(segments))

    for i, (p, q) in enumerate(segments):
        print(f"\nSegment {i+1}")
        print("  Start (voxel XYZ):", np.round(p, 5))
        print("  End   (voxel XYZ):", np.round(q, 5))

print("\nShared-face intersection comparison completed.")
print("No source meshes or segmentation files modified.")
