import json
from pathlib import Path

import nibabel as nib
import numpy as np
import trimesh
from skimage.measure import marching_cubes


# --------------------------------------------------
# 1. Paths and anatomical labels
# --------------------------------------------------

DATA_DIR = Path("Case_08") #Rewrite based off of where your data is stored
OUTPUT_DIR = Path("isaac_sim/anatomy/meshes")

SEG_PATH = DATA_DIR / "topcow_ct_008.nii.gz"

LABELS = {
    1: "BA",
    2: "R_PCA",
    3: "L_PCA",
    4: "R_ICA",
    5: "R_MCA",
    6: "L_ICA",
    7: "L_MCA",
    8: "R_Pcom",
    9: "L_Pcom",
    10: "Acom",
    11: "R_ACA",
    12: "L_ACA",
    15: "Third_A2",
}

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. Load segmentation and spatial metadata
# --------------------------------------------------

print("\nLoading TopCoW segmentation...")

img = nib.load(str(SEG_PATH))
data = np.asarray(img.dataobj)

affine = img.affine
spacing = img.header.get_zooms()[:3]

print("Volume shape:", data.shape)
print("Voxel spacing:", spacing)
print("Orientation:", nib.aff2axcodes(affine))


# --------------------------------------------------
# 3. Reconstruct individual vessel surfaces
# --------------------------------------------------

meshes = {}
statistics = {}

for label, name in LABELS.items():

    print(f"\nProcessing {name} (label {label})...")

    mask = data == label
    voxel_count = int(np.count_nonzero(mask))

    if voxel_count == 0:
        print("  Skipped: no voxels")
        continue

    # Find tight bounding box around this vessel
    coords = np.argwhere(mask)

    bbox_min = coords.min(axis=0)
    bbox_max = coords.max(axis=0) + 1

    # Add one voxel of padding
    crop_min = np.maximum(bbox_min - 1, 0)
    crop_max = np.minimum(bbox_max + 1, data.shape)

    slices = tuple(
        slice(crop_min[i], crop_max[i])
        for i in range(3)
    )

    local_mask = mask[slices].astype(np.uint8)

    # Extract surface using Marching Cubes
    vertices, faces, normals, values = marching_cubes(
        local_mask,
        level=0.5,
        spacing=(1.0, 1.0, 1.0),
        allow_degenerate=False
    )

    # Convert local coordinates to original voxel coordinates
    vertices += crop_min

    # Transform voxel coordinates into physical RAS coordinates (mm)
    vertices_world = nib.affines.apply_affine(
        affine,
        vertices
    )

    mesh = trimesh.Trimesh(
        vertices=vertices_world,
        faces=faces,
        process=False
    )

    meshes[name] = mesh

    statistics[name] = {
        "label": label,
        "voxel_count": voxel_count,
        "vertices": int(len(vertices)),
        "faces": int(len(faces)),
        "watertight": bool(mesh.is_watertight),
    }

    print(f"  Voxels: {voxel_count}")
    print(f"  Vertices: {len(vertices)}")
    print(f"  Faces: {len(faces)}")
    print(f"  Watertight: {mesh.is_watertight}")


# --------------------------------------------------
# 4. Calculate common center for all vessels
# --------------------------------------------------

if not meshes:
    raise RuntimeError("No vessel meshes were generated.")

all_vertices = np.vstack([
    mesh.vertices for mesh in meshes.values()
])

world_min = all_vertices.min(axis=0)
world_max = all_vertices.max(axis=0)

center_ras = (world_min + world_max) / 2.0

print("\nOriginal anatomy bounds (RAS mm):")
print("Minimum:", world_min)
print("Maximum:", world_max)
print("Center:", center_ras)


# --------------------------------------------------
# 5. Export individual OBJ meshes
# --------------------------------------------------

print("\nExporting vessel meshes...")

for name, mesh in meshes.items():

    # Apply the same translation to every vessel
    mesh.vertices -= center_ras

    output_path = OUTPUT_DIR / f"{name}.obj"

    mesh.export(str(output_path))

    print(f"  Exported: {output_path}")


# --------------------------------------------------
# 6. Save reconstruction metadata
# --------------------------------------------------

metadata = {
    "dataset": "TopCoW 2024",
    "patient_id": "008",
    "source": "topcow_ct_008.nii.gz",
    "coordinate_system": "RAS",
    "coordinate_units": "millimeters",
    "mesh_origin": "common_centered_origin",
    "original_world_center_ras_mm": center_ras.tolist(),
    "original_world_bounds_ras_mm": {
        "minimum": world_min.tolist(),
        "maximum": world_max.tolist(),
    },
    "voxel_spacing_mm": [float(v) for v in spacing],
    "voxel_to_ras_affine": affine.tolist(),
    "meshes": statistics,
}

metadata_path = OUTPUT_DIR / "anatomy_metadata.json"

with open(metadata_path, "w") as f:
    json.dump(metadata, f, indent=4)


# --------------------------------------------------
# 7. Summary
# --------------------------------------------------

print("\n===================================")
print("RECONSTRUCTION COMPLETE")
print("===================================")

print("Vessels generated:", len(meshes))
print("Output directory:", OUTPUT_DIR)
print("Metadata:", metadata_path)

for name in meshes:
    print("  -", name)

print("\nAll mesh coordinates are in millimeters.")
print("Common anatomy center is at the origin.")
