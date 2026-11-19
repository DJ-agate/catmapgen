import nibabel as nib
import numpy as np
import trimesh
from pathlib import Path
from skimage.measure import marching_cubes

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

# Plane X=145 in voxel coordinates, transformed to RAS.
# Plane normal is the first row of inverse affine.
inverse_affine = np.linalg.inv(img.affine)

origin = nib.affines.apply_affine(
    img.affine, [145.0, 0.0, 0.0]
)

normal = inverse_affine[0, :3]
normal = normal / np.linalg.norm(normal)

print("Plane origin (RAS):", origin)
print("Plane normal (RAS):", normal)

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

    section = mesh.section(
        plane_origin=origin,
        plane_normal=normal
    )

    print("\n" + "=" * 45)
    print("METHOD:", method.upper())
    print("=" * 45)

    if section is None:
        print("No intersection")
        continue

    planar, transform = section.to_2D()

    print("Section entities:", len(planar.entities))
    print("Section vertices:", len(planar.vertices))
    print("Section paths:", len(planar.discrete))

    for i, path in enumerate(planar.discrete):
        # Transform section coordinates back to 3D RAS,
        # then into original voxel coordinates.
        points_3d = trimesh.transform_points(
            np.column_stack([
                path,
                np.zeros(len(path))
            ]),
            transform
        )

        points_voxel = nib.affines.apply_affine(
            inverse_affine, points_3d
        )

        print(f"\nPath {i+1}:")
        print("Closed:", np.allclose(path[0], path[-1]))
        print("Voxel coordinates (Y,Z):")
        print(np.round(points_voxel[:, 1:3], 5))

print("\nNative mesh-section comparison completed.")
