import json
from pathlib import Path

import nibabel as nib
import numpy as np
import trimesh


# --------------------------------------------------
# 1. Paths
# --------------------------------------------------

ROOT = Path.home() / "catmapgen"
DATA = Path.home() / "datasets/topcow/case008"

SEG_PATH = DATA / "topcow_ct_008.nii.gz"
MESH_PATH = ROOT / "isaac_sim/anatomy/meshes/Acom.obj"
META_PATH = ROOT / "isaac_sim/anatomy/meshes/anatomy_metadata.json"

OUT_DIR = ROOT / "diagnostics/junctions"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. Load original segmentation
# --------------------------------------------------

print("Loading original segmentation...")

img = nib.load(str(SEG_PATH))
data = np.asarray(img.dataobj)
affine = img.affine

mask = data == 10
coords = np.argwhere(mask)

print("Acom voxels:", len(coords))

if len(coords) != 30:
    raise RuntimeError(f"Expected 30 Acom voxels, found {len(coords)}")


# --------------------------------------------------
# 3. Load common anatomy coordinate origin
# --------------------------------------------------

with open(META_PATH) as f:
    metadata = json.load(f)

center_ras = np.asarray(
    metadata["original_world_center_ras_mm"]
)

spacing = np.asarray(img.header.get_zooms()[:3])


# --------------------------------------------------
# 4. Create individual voxel cubes
# --------------------------------------------------

print("\nCreating 3D voxel representation...")

voxel_scene = trimesh.Scene()

cube = trimesh.creation.box(extents=spacing)

voxel_centers = nib.affines.apply_affine(
    affine, coords
) - center_ras

for i, center in enumerate(voxel_centers):

    voxel = cube.copy()
    voxel.apply_translation(center)

    voxel.visual.face_colors = [70, 160, 255, 255]

    voxel_scene.add_geometry(
        voxel,
        node_name=f"Acom_voxel_{i:02d}",
        geom_name=f"Acom_voxel_{i:02d}"
    )


# --------------------------------------------------
# 5. Identify face-connected voxel pairs
# --------------------------------------------------

print("Finding face-connected voxel pairs...")

coord_set = {tuple(c) for c in coords}
connections = []

for c in coords:

    for axis in range(3):

        neighbor = c.copy()
        neighbor[axis] += 1

        if tuple(neighbor) in coord_set:
            connections.append((tuple(c), tuple(neighbor)))

print("Face-connected pairs:", len(connections))


# --------------------------------------------------
# 6. Visualize connections between voxel centers
# --------------------------------------------------

for i, (a, b) in enumerate(connections):

    ia = coords.tolist().index(list(a))
    ib = coords.tolist().index(list(b))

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
        node_name=f"Connection_{i:02d}",
        geom_name=f"Connection_{i:02d}"
    )


# --------------------------------------------------
# 7. Export voxel visualization in meters
# --------------------------------------------------

mm_to_m = np.diag([0.001, 0.001, 0.001, 1.0])

voxel_scene.apply_transform(mm_to_m)

voxel_path = OUT_DIR / "acom_voxels.glb"
voxel_scene.export(str(voxel_path))


# --------------------------------------------------
# 8. Export reconstructed surface separately
# --------------------------------------------------

print("\nLoading reconstructed Acom surface...")

surface = trimesh.load(
    str(MESH_PATH),
    force="mesh",
    process=False
)

surface.visual.face_colors = [240, 120, 150, 255]

surface_scene = trimesh.Scene()
surface_scene.add_geometry(
    surface,
    node_name="Acom_reconstructed_surface",
    geom_name="Acom_reconstructed_surface"
)

surface_scene.apply_transform(mm_to_m)

surface_path = OUT_DIR / "acom_surface.glb"
surface_scene.export(str(surface_path))


# --------------------------------------------------
# 9. Summary
# --------------------------------------------------

print("\n===================================")
print("ACOM VISUALIZATION COMPLETE")
print("===================================")

print("Original voxels:", len(coords))
print("Face-connected pairs:", len(connections))
print("Voxel GLB:", voxel_path)
print("Surface GLB:", surface_path)

print("\nBoth files use meters.")
print("Original segmentation and meshes unchanged.")
