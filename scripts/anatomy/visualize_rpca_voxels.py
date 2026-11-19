import json
from pathlib import Path

import nibabel as nib
import numpy as np
import trimesh

ROOT = Path.home() / "catmapgen"
DATA = Path.home() / "datasets/topcow/case008"

SEG_PATH = DATA / "topcow_ct_008.nii.gz"
MESH_PATH = ROOT / "isaac_sim/anatomy/meshes/R_PCA.obj"
META_PATH = ROOT / "isaac_sim/anatomy/meshes/anatomy_metadata.json"

OUT_DIR = ROOT / "diagnostics/junctions"
OUT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading R_PCA segmentation...")

img = nib.load(str(SEG_PATH))
data = np.asarray(img.dataobj)
affine = img.affine

mask = data == 2
coords = np.argwhere(mask)

print("R_PCA voxels:", len(coords))

if len(coords) != 496:
    raise RuntimeError(f"Expected 496 R_PCA voxels, found {len(coords)}")

with open(META_PATH) as f:
    metadata = json.load(f)

center_ras = np.asarray(metadata["original_world_center_ras_mm"])
spacing = np.asarray(img.header.get_zooms()[:3])

voxel_centers = nib.affines.apply_affine(
    affine, coords
) - center_ras

print("Creating voxel visualization...")

voxel_scene = trimesh.Scene()
cube = trimesh.creation.box(extents=spacing)

for i, center in enumerate(voxel_centers):
    voxel = cube.copy()
    voxel.apply_translation(center)
    voxel.visual.face_colors = [70, 160, 255, 255]

    voxel_scene.add_geometry(
        voxel,
        node_name=f"R_PCA_voxel_{i:03d}"
    )

print("Finding face-connected voxel pairs...")

coord_to_index = {
    tuple(c): i for i, c in enumerate(coords)
}

connections = []

for i, c in enumerate(coords):
    for axis in range(3):
        neighbor = c.copy()
        neighbor[axis] += 1

        j = coord_to_index.get(tuple(neighbor))

        if j is not None:
            connections.append((i, j))

print("Face-connected pairs:", len(connections))

for i, (ia, ib) in enumerate(connections):
    p1 = voxel_centers[ia]
    p2 = voxel_centers[ib]

    connector = trimesh.creation.cylinder(
        radius=0.06,
        segment=[p1, p2],
        sections=8
    )
    connector.visual.face_colors = [255, 190, 40, 255]

    voxel_scene.add_geometry(
        connector,
        node_name=f"Connection_{i:03d}"
    )

mm_to_m = np.diag([0.001, 0.001, 0.001, 1.0])

voxel_scene.apply_transform(mm_to_m)

voxel_path = OUT_DIR / "rpca_voxels.glb"
voxel_scene.export(str(voxel_path))

print("Loading reconstructed R_PCA surface...")

surface = trimesh.load(
    str(MESH_PATH),
    force="mesh",
    process=False
)

surface.visual.face_colors = [240, 120, 150, 255]

surface_scene = trimesh.Scene()
surface_scene.add_geometry(
    surface,
    node_name="R_PCA_reconstructed_surface"
)

surface_scene.apply_transform(mm_to_m)

surface_path = OUT_DIR / "rpca_surface.glb"
surface_scene.export(str(surface_path))

print("\n===================================")
print("R_PCA VISUALIZATION COMPLETE")
print("===================================")
print("Original voxels:", len(coords))
print("Face-connected pairs:", len(connections))
print("Voxel GLB:", voxel_path)
print("Surface GLB:", surface_path)
print("\nBoth files use meters.")
print("Original segmentation and meshes unchanged.")
