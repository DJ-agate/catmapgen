import nibabel as nib
import numpy as np
import trimesh
import matplotlib.pyplot as plt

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
inverse_affine = np.linalg.inv(img.affine)

# Shared face plane: X = 145 voxel coordinates
plane_x = 145.0

origin = nib.affines.apply_affine(
    img.affine, [plane_x, 0, 0]
)

normal = inverse_affine[0, :3]
normal /= np.linalg.norm(normal)

sections = {}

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

    planar, transform = section.to_2D()

    paths = []

    for path in planar.discrete:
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

        paths.append(points_voxel[:, 1:3])

    sections[method] = paths

# Original voxel cross-section at X=145
original_slice = mask[145, 126:131, 71:76]

fig, axes = plt.subplots(1, 3, figsize=(17, 6))

# Original segmentation
ax = axes[0]

for j in range(5):
    for k in range(5):
        if original_slice[j, k]:
            ax.scatter(
                126+j, 71+k,
                s=300,
                marker="s",
                color="royalblue",
                edgecolors="black"
            )

ax.set_title("Original Acom voxels (X=145)")

# Lewiner and Lorensen sections
for ax, method, title in [
    (axes[1], "lewiner", "Lewiner: one contour"),
    (axes[2], "lorensen", "Lorensen: two contours")
]:
    for i, path in enumerate(sections[method]):
        ax.plot(
            path[:, 0],
            path[:, 1],
            linewidth=2,
            marker="o",
            markersize=4,
            label=f"Path {i+1}"
        )

    ax.set_title(title)
    ax.legend()

# Same coordinate limits and aspect
for ax in axes:
    ax.set_xlim(125.5, 130.5)
    ax.set_ylim(70.5, 75.5)
    ax.set_aspect("equal")
    ax.set_xlabel("Y voxel coordinate")
    ax.set_ylabel("Z voxel coordinate")
    ax.grid(True, alpha=0.25)

fig.suptitle(
    "Acom shared-face cross-section comparison | X = 145",
    fontsize=14
)

plt.tight_layout()

out = ROOT / "diagnostics/junctions/acom_shared_face_comparison.png"
out.parent.mkdir(parents=True, exist_ok=True)

plt.savefig(out, dpi=220, bbox_inches="tight")

print("Lewiner paths:", len(sections["lewiner"]))
print("Lorensen paths:", len(sections["lorensen"]))
print("Saved:", out)
