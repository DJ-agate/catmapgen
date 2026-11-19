import nibabel as nib
import numpy as np
import trimesh
import matplotlib.pyplot as plt

from pathlib import Path
from skimage.measure import marching_cubes

ROOT = Path.home() / "catmapgen"
DATA = Path.home() / "datasets/topcow/case008"

# Load original segmentation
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
affine = img.affine.copy()

# Extract both meshes using identical input
meshes = {}

for method in ["lewiner", "lorensen"]:
    v, f, _, _ = marching_cubes(
        volume,
        level=0.5,
        spacing=tuple(spacing),
        method=method,
        allow_degenerate=False
    )

    voxel_coords = v / spacing + crop_lo
    world = nib.affines.apply_affine(affine, voxel_coords)

    meshes[method] = trimesh.Trimesh(
        vertices=world,
        faces=f,
        process=True
    )

lewiner = meshes["lewiner"]
lorensen = meshes["lorensen"]

# Sample both surfaces
np.random.seed(42)
N = 20000

samples = {}
for name, mesh in meshes.items():
    samples[name], _ = trimesh.sample.sample_surface(mesh, N)

# Exact nearest-triangle queries for sampled points
results = {}

for source_name, target_name in [
    ("lewiner", "lorensen"),
    ("lorensen", "lewiner")
]:
    source_points = samples[source_name]

    closest, distances, _ = trimesh.proximity.closest_point(
        meshes[target_name], source_points
    )

    results[source_name] = {
        "points": source_points,
        "closest": closest,
        "distances": distances
    }

# Select the largest disagreement in either direction
candidates = []

for name, result in results.items():
    idx = np.argmax(result["distances"])
    candidates.append((
        result["distances"][idx],
        name,
        idx
    ))

max_distance, source_name, max_idx = max(candidates)

result = results[source_name]
point_a = result["points"][max_idx]
point_b = result["closest"][max_idx]
center = (point_a + point_b) / 2

print("\nLargest sampled disagreement")
print("Direction:", source_name)
print("Distance (mm):", max_distance)
print("Source point (RAS mm):", point_a)
print("Closest point (RAS mm):", point_b)
print("Zoom center (RAS mm):", center)

# Convert original voxel centers to RAS
voxel_world = nib.affines.apply_affine(affine, coords)

# Find voxels near the disagreement region
voxel_dist = np.linalg.norm(voxel_world - center, axis=1)
near_voxels = voxel_world[voxel_dist < 2.0]

print("Original Acom voxels:", len(voxel_world))
print("Voxels within 2 mm of zoom center:", len(near_voxels))

# Plot
fig = plt.figure(figsize=(18, 8))

ax1 = fig.add_subplot(121, projection="3d")
ax2 = fig.add_subplot(122, projection="3d")

def draw_mesh(ax, mesh, alpha):
    ax.plot_trisurf(
        mesh.vertices[:, 0],
        mesh.vertices[:, 1],
        mesh.vertices[:, 2],
        triangles=mesh.faces,
        alpha=alpha
    )

# Full view
draw_mesh(ax1, lewiner, 0.35)
draw_mesh(ax1, lorensen, 0.35)

ax1.scatter(
    voxel_world[:, 0],
    voxel_world[:, 1],
    voxel_world[:, 2],
    s=18,
    color="gold",
    label="Original voxel centers"
)

ax1.scatter(*point_a, color="red", s=65, label="Source point")
ax1.scatter(*point_b, color="black", s=65, label="Closest point")
ax1.plot(
    [point_a[0], point_b[0]],
    [point_a[1], point_b[1]],
    [point_a[2], point_b[2]],
    color="red",
    linewidth=2
)

ax1.set_title("Full Acom: both surfaces")
ax1.legend(fontsize=8)

# Zoomed view
draw_mesh(ax2, lewiner, 0.35)
draw_mesh(ax2, lorensen, 0.35)

ax2.scatter(
    near_voxels[:, 0],
    near_voxels[:, 1],
    near_voxels[:, 2],
    s=55,
    color="gold",
    label="Nearby voxel centers"
)

ax2.scatter(*point_a, color="red", s=90, label="Source")
ax2.scatter(*point_b, color="black", s=90, label="Closest")
ax2.plot(
    [point_a[0], point_b[0]],
    [point_a[1], point_b[1]],
    [point_a[2], point_b[2]],
    color="red",
    linewidth=3
)

# Zoom limits: 2 mm around disagreement center
radius = 2.0
ax2.set_xlim(center[0] - radius, center[0] + radius)
ax2.set_ylim(center[1] - radius, center[1] + radius)
ax2.set_zlim(center[2] - radius, center[2] + radius)

ax2.set_title("Zoom: maximum disagreement region")
ax2.legend(fontsize=8)

for ax in [ax1, ax2]:
    ax.set_xlabel("X (RAS mm)")
    ax.set_ylabel("Y (RAS mm)")
    ax.set_zlabel("Z (RAS mm)")

plt.tight_layout()

out = ROOT / "diagnostics/junctions/acom_local_disagreement.png"
out.parent.mkdir(parents=True, exist_ok=True)

plt.savefig(out, dpi=220)
print("\nSaved:", out)
