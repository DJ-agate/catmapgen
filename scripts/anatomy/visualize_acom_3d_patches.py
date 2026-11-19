import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from skimage.measure import marching_cubes
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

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

# Local region in original voxel coordinates
BOUNDS = {
    "x": (143.5, 146.5),
    "y": (126.5, 130.5),
    "z": (71.5, 75.5)
}

def draw_voxel_cubes(ax, voxel_coords):
    for x, y, z in voxel_coords:
        corners = np.array([
            [x, y, z],
            [x+1, y, z],
            [x+1, y+1, z],
            [x, y+1, z],
            [x, y, z+1],
            [x+1, y, z+1],
            [x+1, y+1, z+1],
            [x, y+1, z+1]
        ])

        faces = [
            [corners[i] for i in [0,1,2,3]],
            [corners[i] for i in [4,5,6,7]],
            [corners[i] for i in [0,1,5,4]],
            [corners[i] for i in [2,3,7,6]],
            [corners[i] for i in [1,2,6,5]],
            [corners[i] for i in [0,3,7,4]]
        ]

        collection = Poly3DCollection(
            faces,
            facecolors="royalblue",
            edgecolors="black",
            linewidths=0.5,
            alpha=0.18
        )
        ax.add_collection3d(collection)

def draw_patch(ax, method):
    vertices, faces, _, _ = marching_cubes(
        volume,
        level=0.5,
        spacing=tuple(spacing),
        method=method,
        allow_degenerate=False
    )

    voxel_vertices = vertices / spacing + crop_lo

    # Keep triangles within the local region
    face_vertices = voxel_vertices[faces]
    centroids = face_vertices.mean(axis=1)

    keep = (
        (centroids[:,0] >= BOUNDS["x"][0]) &
        (centroids[:,0] <= BOUNDS["x"][1]) &
        (centroids[:,1] >= BOUNDS["y"][0]) &
        (centroids[:,1] <= BOUNDS["y"][1]) &
        (centroids[:,2] >= BOUNDS["z"][0]) &
        (centroids[:,2] <= BOUNDS["z"][1])
    )

    local_faces = face_vertices[keep]

    print(
        method.upper(),
        "local triangles:",
        len(local_faces)
    )

    collection = Poly3DCollection(
        local_faces,
        facecolors="darkorange" if method == "lorensen" else "teal",
        edgecolors="black",
        linewidths=0.8,
        alpha=0.65
    )

    ax.add_collection3d(collection)

def configure_axes(ax, title):
    ax.set_title(title)
    ax.set_xlim(*BOUNDS["x"])
    ax.set_ylim(*BOUNDS["y"])
    ax.set_zlim(*BOUNDS["z"])
    ax.set_xlabel("X voxel")
    ax.set_ylabel("Y voxel")
    ax.set_zlabel("Z voxel")
    ax.set_box_aspect((3, 4, 4))
    ax.view_init(elev=25, azim=-55)

# Original occupied voxels inside local region
local_voxels = coords[
    (coords[:,0] >= 143) & (coords[:,0] <= 146) &
    (coords[:,1] >= 126) & (coords[:,1] <= 130) &
    (coords[:,2] >= 71) & (coords[:,2] <= 75)
]

print("Original local Acom voxels:", len(local_voxels))

fig = plt.figure(figsize=(18, 7))

ax1 = fig.add_subplot(131, projection="3d")
draw_voxel_cubes(ax1, local_voxels)
configure_axes(ax1, "Original Acom voxel cubes")

ax2 = fig.add_subplot(132, projection="3d")
draw_voxel_cubes(ax2, local_voxels)
draw_patch(ax2, "lewiner")
configure_axes(ax2, "Lewiner local surface")

ax3 = fig.add_subplot(133, projection="3d")
draw_voxel_cubes(ax3, local_voxels)
draw_patch(ax3, "lorensen")
configure_axes(ax3, "Lorensen local surface")

fig.suptitle(
    "Acom 3D local patch comparison | Shared face X=145",
    fontsize=14
)

plt.tight_layout()

out = ROOT / "diagnostics/junctions/acom_3d_patch_comparison.png"
out.parent.mkdir(parents=True, exist_ok=True)

plt.savefig(out, dpi=220, bbox_inches="tight")
print("Saved:", out)
