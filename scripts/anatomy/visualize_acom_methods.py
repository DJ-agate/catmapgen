import nibabel as nib
import numpy as np
import trimesh

from pathlib import Path
from skimage.measure import marching_cubes
import matplotlib.pyplot as plt

ROOT = Path.home() / "catmapgen"
DATA = Path.home() / "datasets/topcow/case008"

img = nib.load(str(DATA / "topcow_ct_008.nii.gz"))
data = np.asarray(img.dataobj)
affine = img.affine

mask = data == 10
coords = np.argwhere(mask)

lo = coords.min(axis=0)
hi = coords.max(axis=0) + 1

crop_lo = np.maximum(lo - 1, 0)
crop_hi = np.minimum(hi + 1, data.shape)

slices = tuple(slice(crop_lo[i], crop_hi[i]) for i in range(3))
volume = mask[slices].astype(np.uint8)

spacing = np.asarray(img.header.get_zooms()[:3])

def extract(method):
    v, f, _, _ = marching_cubes(
        volume,
        level=0.5,
        spacing=tuple(spacing),
        method=method,
        allow_degenerate=False
    )
    voxel_coords = v / spacing + crop_lo
    world = nib.affines.apply_affine(affine, voxel_coords)
    return trimesh.Trimesh(vertices=world, faces=f, process=True)

lewiner = extract("lewiner")
lorensen = extract("lorensen")

# Original voxel centres in RAS coordinates
voxel_centres = nib.affines.apply_affine(affine, coords)

fig = plt.figure(figsize=(16, 5))

items = [
    ("Original Acom voxels (30)", None),
    ("Lewiner (Euler = 0)", lewiner),
    ("Lorensen (Euler = 2)", lorensen)
]

for i, (title, mesh) in enumerate(items):

    ax = fig.add_subplot(1, 3, i + 1, projection="3d")
    ax.set_title(title)

    if mesh is None:
        ax.scatter(
            voxel_centres[:, 0],
            voxel_centres[:, 1],
            voxel_centres[:, 2],
            s=75
        )
    else:
        ax.plot_trisurf(
            mesh.vertices[:, 0],
            mesh.vertices[:, 1],
            mesh.vertices[:, 2],
            triangles=mesh.faces,
            alpha=0.85
        )

    ax.set_xlabel("X (RAS mm)")
    ax.set_ylabel("Y (RAS mm)")
    ax.set_zlabel("Z (RAS mm)")
    ax.set_box_aspect((1, 1, 1))

output = ROOT / "diagnostics/junctions/acom_method_comparison.png"

plt.tight_layout()
plt.savefig(output, dpi=200)
plt.close()

print("Saved:", output)
print("Original segmentation and OBJ unchanged.")
