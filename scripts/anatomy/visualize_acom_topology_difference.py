import nibabel as nib
import numpy as np
import trimesh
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

BOUNDS = {
    "x": (143.5, 146.5),
    "y": (126.5, 130.5),
    "z": (71.5, 75.5)
}

def build_mesh(method):
    vertices, faces, _, _ = marching_cubes(
        volume,
        level=0.5,
        spacing=tuple(spacing),
        method=method,
        allow_degenerate=False
    )

    # Physical coordinates in mm, relative to voxel origin
    vertices_mm = vertices + crop_lo * spacing

    mesh = trimesh.Trimesh(
        vertices=vertices_mm,
        faces=faces,
        process=False
    )

    return mesh

lewiner = build_mesh("lewiner")
lorensen = build_mesh("lorensen")

def select_local_faces(mesh):
    centroids_mm = mesh.triangles_center
    centroids_voxel = centroids_mm / spacing

    keep = (
        (centroids_voxel[:, 0] >= BOUNDS["x"][0]) &
        (centroids_voxel[:, 0] <= BOUNDS["x"][1]) &
        (centroids_voxel[:, 1] >= BOUNDS["y"][0]) &
        (centroids_voxel[:, 1] <= BOUNDS["y"][1]) &
        (centroids_voxel[:, 2] >= BOUNDS["z"][0]) &
        (centroids_voxel[:, 2] <= BOUNDS["z"][1])
    )

    return np.flatnonzero(keep)

li = select_local_faces(lewiner)
ri = select_local_faces(lorensen)

# Compare local triangle centroids against the opposite full surface.
ld = trimesh.proximity.closest_point(
    lorensen,
    lewiner.triangles_center[li]
)[1]

rd = trimesh.proximity.closest_point(
    lewiner,
    lorensen.triangles_center[ri]
)[1]

# Geometric disagreement threshold in mm.
THRESHOLD = 0.10

l_diff = li[ld > THRESHOLD]
r_diff = ri[rd > THRESHOLD]

print("Lewiner local triangles:", len(li))
print("Lorensen local triangles:", len(ri))
print("Threshold:", THRESHOLD, "mm")
print("Lewiner differing triangles:", len(l_diff))
print("Lorensen differing triangles:", len(r_diff))
print("Lewiner max centroid distance:", ld.max(), "mm")
print("Lorensen max centroid distance:", rd.max(), "mm")

# Plot local voxel cubes.
local_voxels = coords[
    (coords[:, 0] >= 143) & (coords[:, 0] <= 146) &
    (coords[:, 1] >= 126) & (coords[:, 1] <= 130) &
    (coords[:, 2] >= 71) & (coords[:, 2] <= 75)
]

def draw_voxels(ax):
    for x, y, z in local_voxels:
        corners = np.array([
            [x, y, z], [x+1, y, z],
            [x+1, y+1, z], [x, y+1, z],
            [x, y, z+1], [x+1, y, z+1],
            [x+1, y+1, z+1], [x, y+1, z+1]
        ])

        faces = [
            [corners[i] for i in ids]
            for ids in [
                [0,1,2,3], [4,5,6,7],
                [0,1,5,4], [2,3,7,6],
                [1,2,6,5], [0,3,7,4]
            ]
        ]

        ax.add_collection3d(
            Poly3DCollection(
                faces,
                facecolors="royalblue",
                edgecolors="black",
                linewidths=0.3,
                alpha=0.12
            )
        )

def draw_triangles(ax, mesh, indices, color, alpha):
    # Mesh vertices already include crop_lo in physical coordinates.
    # Convert mm back to global voxel coordinates only.
    triangles_voxel = mesh.triangles[indices] / spacing

    ax.add_collection3d(
        Poly3DCollection(
            triangles_voxel,
            facecolors=color,
            edgecolors="black",
            linewidths=0.5,
            alpha=alpha
        )
    )

def setup(ax, title):
    ax.set_title(title)
    ax.set_xlim(*BOUNDS["x"])
    ax.set_ylim(*BOUNDS["y"])
    ax.set_zlim(*BOUNDS["z"])
    ax.set_xlabel("X voxel")
    ax.set_ylabel("Y voxel")
    ax.set_zlabel("Z voxel")
    ax.set_box_aspect((3, 4, 4))
    ax.view_init(elev=25, azim=-55)

fig = plt.figure(figsize=(18, 7))

ax1 = fig.add_subplot(131, projection="3d")
draw_voxels(ax1)
draw_triangles(ax1, lewiner, li, "teal", 0.65)
draw_triangles(ax1, lewiner, l_diff, "red", 1.0)
setup(ax1, "Lewiner: differing triangles in red")

ax2 = fig.add_subplot(132, projection="3d")
draw_voxels(ax2)
draw_triangles(ax2, lorensen, ri, "darkorange", 0.65)
draw_triangles(ax2, lorensen, r_diff, "red", 1.0)
setup(ax2, "Lorensen: differing triangles in red")

ax3 = fig.add_subplot(133, projection="3d")
draw_voxels(ax3)
draw_triangles(ax3, lewiner, li, "teal", 0.35)
draw_triangles(ax3, lorensen, ri, "darkorange", 0.35)
setup(ax3, "Surface overlay")

fig.suptitle(
    "Acom local surface disagreement | threshold = 0.10 mm"
)

plt.tight_layout()

out = ROOT / "diagnostics/junctions/acom_topology_difference.png"
out.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(out, dpi=220, bbox_inches="tight")

print("Saved:", out)

# ---------------------------------------------------------
# Focused view: only geometrically differing triangles
# ---------------------------------------------------------

fig2 = plt.figure(figsize=(13, 6))

ax1 = fig2.add_subplot(121, projection="3d")
draw_triangles(ax1, lewiner, l_diff, "red", 1.0)
setup(ax1, "Lewiner: isolated differing triangles")

ax2 = fig2.add_subplot(122, projection="3d")
draw_triangles(ax2, lorensen, r_diff, "red", 1.0)
setup(ax2, "Lorensen: isolated differing triangles")

def print_triangle_centroids(mesh, indices, method):
    centroids = mesh.triangles_center[indices] / spacing

    print("\\n" + method.upper() + " differing triangle centroids")
    for i, point in zip(indices, centroids):
        print(f"Triangle {i}: X={point[0]:.3f}, "
              f"Y={point[1]:.3f}, Z={point[2]:.3f}")

print_triangle_centroids(lewiner, l_diff, "Lewiner")
print_triangle_centroids(lorensen, r_diff, "Lorensen")

fig2.suptitle("Isolated geometric disagreement | threshold = 0.10 mm")
plt.tight_layout()

out2 = ROOT / "diagnostics/junctions/acom_isolated_differences.png"
plt.savefig(out2, dpi=220, bbox_inches="tight")
print("Saved:", out2)

