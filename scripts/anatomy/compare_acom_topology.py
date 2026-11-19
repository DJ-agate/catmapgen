import nibabel as nib
import numpy as np
import trimesh

from pathlib import Path
from skimage.measure import marching_cubes


ROOT = Path.home() / "catmapgen"
DATA = Path.home() / "datasets/topcow/case008"

SEG_PATH = DATA / "topcow_ct_008.nii.gz"
MESH_PATH = ROOT / "isaac_sim/anatomy/meshes/Acom.obj"

LABEL = 10

print("Loading original segmentation...")
img = nib.load(str(SEG_PATH))
data = np.asarray(img.dataobj)

mask = (data == LABEL)

coords = np.argwhere(mask)
lo = coords.min(axis=0)
hi = coords.max(axis=0) + 1

# Add one voxel of background padding
crop_lo = np.maximum(lo - 1, 0)
crop_hi = np.minimum(hi + 1, data.shape)

slices = tuple(
    slice(crop_lo[i], crop_hi[i])
    for i in range(3)
)

volume = mask[slices].astype(np.uint8)

spacing = np.asarray(img.header.get_zooms()[:3])
affine = img.affine.copy()

print("Acom voxels:", int(mask.sum()))
print("Crop shape:", volume.shape)
print("Voxel spacing:", spacing)

# Compare extraction methods on identical data
for method in ["lewiner", "lorensen"]:

    print("\n" + "=" * 45)
    print("METHOD:", method.upper())
    print("=" * 45)

    vertices, faces, _, _ = marching_cubes(
        volume,
        level=0.5,
        spacing=tuple(spacing),
        method=method,
        allow_degenerate=False
    )

    # Convert physical crop coordinates to RAS
    voxel_coords = vertices / spacing + crop_lo
    world_vertices = nib.affines.apply_affine(
        affine,
        voxel_coords
    )

    mesh = trimesh.Trimesh(
        vertices=world_vertices,
        faces=faces,
        process=True
    )

    print("Vertices:", len(mesh.vertices))
    print("Faces:", len(mesh.faces))
    print("Edges:", len(mesh.edges_unique))
    print("Components:", len(mesh.split()))
    print("Euler characteristic:", mesh.euler_number)
    print("Watertight:", mesh.is_watertight)
    print("Winding consistent:", mesh.is_winding_consistent)
    print("Signed volume:", mesh.volume)

# Inspect existing OBJ
print("\n" + "=" * 45)
print("EXISTING OBJ")
print("=" * 45)

original = trimesh.load(
    str(MESH_PATH),
    force="mesh",
    process=True
)

print("Euler characteristic:", original.euler_number)
print("Watertight:", original.is_watertight)
print("Components:", len(original.split()))

print("\nAll tests completed. No source files modified.")
