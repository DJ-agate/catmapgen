import nibabel as nib
import numpy as np
import trimesh
import matplotlib.pyplot as plt

from pathlib import Path
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes


ROOT = Path.home() / "catmapgen"
DATA = Path.home() / "datasets/topcow/case008"

SEG_PATH = DATA / "topcow_ct_008.nii.gz"

LABEL = 10
N_SAMPLES = 12000
THRESHOLD_MM = 0.25

print("Loading segmentation...")
img = nib.load(str(SEG_PATH))
data = np.asarray(img.dataobj)
mask = data == LABEL

coords = np.argwhere(mask)
lo = coords.min(axis=0)
hi = coords.max(axis=0) + 1

crop_lo = np.maximum(lo - 1, 0)
crop_hi = np.minimum(hi + 1, data.shape)

slices = tuple(
    slice(crop_lo[i], crop_hi[i])
    for i in range(3)
)

volume = mask[slices].astype(np.uint8)

spacing = np.asarray(img.header.get_zooms()[:3])
affine = img.affine.copy()

meshes = {}

for method in ["lewiner", "lorensen"]:
    print(f"Extracting {method}...")

    vertices, faces, _, _ = marching_cubes(
        volume,
        level=0.5,
        spacing=tuple(spacing),
        method=method,
        allow_degenerate=False
    )

    voxel_coords = vertices / spacing + crop_lo
    world_vertices = nib.affines.apply_affine(
        affine,
        voxel_coords
    )

    meshes[method] = trimesh.Trimesh(
        vertices=world_vertices,
        faces=faces,
        process=True
    )

lewiner = meshes["lewiner"]
lorensen = meshes["lorensen"]

print("\nSampling both surfaces...")
np.random.seed(42)

lew_samples, _ = trimesh.sample.sample_surface(
    lewiner, N_SAMPLES
)

lor_samples, _ = trimesh.sample.sample_surface(
    lorensen, N_SAMPLES
)

# Approximate symmetric surface distances
lor_tree = cKDTree(lor_samples)
lew_tree = cKDTree(lew_samples)

lew_dist, _ = lor_tree.query(lew_samples)
lor_dist, _ = lew_tree.query(lor_samples)

print("\nSurface distance statistics (mm):")
print(
    "Lewiner -> Lorensen:",
    "mean =", np.mean(lew_dist),
    "max =", np.max(lew_dist)
)
print(
    "Lorensen -> Lewiner:",
    "mean =", np.mean(lor_dist),
    "max =", np.max(lor_dist)
)

print(
    "\nPoints beyond threshold:",
    THRESHOLD_MM, "mm"
)
print(
    "Lewiner samples:",
    np.sum(lew_dist > THRESHOLD_MM)
)
print(
    "Lorensen samples:",
    np.sum(lor_dist > THRESHOLD_MM)
)

# Original voxel centers in RAS
voxel_world = nib.affines.apply_affine(
    affine, coords
)

# Plot
fig = plt.figure(figsize=(18, 6))

ax1 = fig.add_subplot(131, projection="3d")
ax2 = fig.add_subplot(132, projection="3d")
ax3 = fig.add_subplot(133, projection="3d")

ax1.scatter(
    voxel_world[:, 0],
    voxel_world[:, 1],
    voxel_world[:, 2],
    s=35
)
ax1.set_title("Original Acom voxels")

# Lewiner surface + points with large distance
ax2.plot_trisurf(
    lewiner.vertices[:, 0],
    lewiner.vertices[:, 1],
    lewiner.vertices[:, 2],
    triangles=lewiner.faces,
    alpha=0.35
)

bad_lew = lew_samples[lew_dist > THRESHOLD_MM]

if len(bad_lew):
    ax2.scatter(
        bad_lew[:, 0],
        bad_lew[:, 1],
        bad_lew[:, 2],
        color="red",
        s=5
    )

ax2.set_title("Lewiner: disagreement regions in red")

# Lorensen surface + points with large distance
ax3.plot_trisurf(
    lorensen.vertices[:, 0],
    lorensen.vertices[:, 1],
    lorensen.vertices[:, 2],
    triangles=lorensen.faces,
    alpha=0.35
)

bad_lor = lor_samples[lor_dist > THRESHOLD_MM]

if len(bad_lor):
    ax3.scatter(
        bad_lor[:, 0],
        bad_lor[:, 1],
        bad_lor[:, 2],
        color="red",
        s=5
    )

ax3.set_title("Lorensen: disagreement regions in red")

for ax in [ax1, ax2, ax3]:
    ax.set_xlabel("X (RAS mm)")
    ax.set_ylabel("Y (RAS mm)")
    ax.set_zlabel("Z (RAS mm)")

plt.tight_layout()

out = ROOT / "diagnostics/junctions/acom_disagreement.png"
out.parent.mkdir(parents=True, exist_ok=True)

plt.savefig(out, dpi=200)
print("\nSaved:", out)
