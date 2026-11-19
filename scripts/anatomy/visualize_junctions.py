import json
import csv
from pathlib import Path
from itertools import product
from collections import defaultdict

import nibabel as nib
import numpy as np
import trimesh


# --------------------------------------------------
# 1. Paths and labels
# --------------------------------------------------

ROOT = Path.home() / "catmapgen"
DATA = Path.home() / "datasets/topcow/case008"

MESH_DIR = ROOT / "isaac_sim/anatomy/meshes"
OUT_DIR = ROOT / "diagnostics/junctions"

SEG_PATH = DATA / "topcow_ct_008.nii.gz"
META_PATH = MESH_DIR / "anatomy_metadata.json"

OUT_DIR.mkdir(parents=True, exist_ok=True)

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
}

PALETTE = {
    "BA":    [220, 70, 70, 255],
    "R_PCA": [70, 130, 230, 255],
    "L_PCA": [90, 190, 230, 255],
    "R_ICA": [230, 150, 50, 255],
    "R_MCA": [230, 210, 70, 255],
    "L_ICA": [180, 100, 220, 255],
    "L_MCA": [210, 130, 230, 255],
    "R_Pcom":[70, 190, 130, 255],
    "L_Pcom":[70, 210, 180, 255],
    "Acom":  [255, 255, 255, 255],
    "R_ACA": [240, 100, 130, 255],
    "L_ACA": [150, 170, 240, 255],
}


# --------------------------------------------------
# 2. Load metadata and segmentation
# --------------------------------------------------

print("Loading segmentation and metadata...")

img = nib.load(str(SEG_PATH))
data = np.asarray(img.dataobj)
affine = img.affine

with open(META_PATH) as f:
    metadata = json.load(f)

center_ras = np.asarray(
    metadata["original_world_center_ras_mm"]
)

spacing = np.asarray(img.header.get_zooms()[:3])

print("Volume shape:", data.shape)
print("Voxel spacing:", spacing)
print("Centered anatomy origin:", center_ras)


# --------------------------------------------------
# 3. Load existing vessel meshes
# --------------------------------------------------

print("\nLoading existing vessel meshes...")

scene = trimesh.Scene()

for name in LABELS.values():

    path = MESH_DIR / f"{name}.obj"

    if not path.exists():
        raise FileNotFoundError(path)

    mesh = trimesh.load(
        str(path),
        force="mesh",
        process=False
    )

    mesh.visual.face_colors = PALETTE[name]

    scene.add_geometry(
        mesh,
        node_name=name,
        geom_name=name
    )

    print(f"  Loaded {name}: {len(mesh.vertices)} vertices")


# --------------------------------------------------
# 4. Find all inter-label contacts
# --------------------------------------------------

print("\nCalculating junction contacts...")

contacts = defaultdict(
    lambda: {
        "face": 0,
        "edge": 0,
        "corner": 0,
        "midpoints": []
    }
)

for offset in product([-1, 0, 1], repeat=3):

    if offset == (0, 0, 0):
        continue

    # One direction per voxel-neighbour relationship
    if offset < (0, 0, 0):
        continue

    a_slices = []
    b_slices = []

    for axis, step in enumerate(offset):

        if step > 0:
            a_slices.append(slice(None, -step))
            b_slices.append(slice(step, None))

        elif step < 0:
            a_slices.append(slice(-step, None))
            b_slices.append(slice(None, step))

        else:
            a_slices.append(slice(None))
            b_slices.append(slice(None))

    a = data[tuple(a_slices)]
    b = data[tuple(b_slices)]

    valid = (
        (a > 0) &
        (b > 0) &
        (a != b)
    )

    locations = np.argwhere(valid)

    if len(locations) == 0:
        continue

    pairs = np.sort(
        np.stack([a[valid], b[valid]], axis=1),
        axis=1
    )

    unique_pairs, inverse = np.unique(
        pairs,
        axis=0,
        return_inverse=True
    )

    kind = {
        1: "face",
        2: "edge",
        3: "corner"
    }[sum(v != 0 for v in offset)]

    # Convert cropped array indices back to original voxel indices
    start_a = np.array([
        0 if s.start is None else s.start
        for s in a_slices
    ])

    voxel_a = locations + start_a
    voxel_b = voxel_a + np.asarray(offset)

    # Midpoint of each neighbouring voxel pair
    midpoint_voxels = (voxel_a + voxel_b) / 2.0

    # Convert to original physical RAS coordinates
    midpoint_ras = nib.affines.apply_affine(
        affine,
        midpoint_voxels
    )

    # Convert to common centred anatomy coordinates
    midpoint_centered = midpoint_ras - center_ras

    for pair_index, pair in enumerate(unique_pairs):

        key = tuple(int(v) for v in pair)

        selected = inverse == pair_index
        count = int(np.count_nonzero(selected))

        contacts[key][kind] += count

        contacts[key]["midpoints"].append(
            midpoint_centered[selected]
        )


# --------------------------------------------------
# 5. Calculate junction locations and add markers
# --------------------------------------------------

print("\nCreating junction markers...")

summary = []

for (label_a, label_b), contact in sorted(contacts.items()):

    name_a = LABELS[int(label_a)]
    name_b = LABELS[int(label_b)]

    all_midpoints = np.vstack(contact["midpoints"])

    # Median gives a robust representative location
    junction_center = np.median(all_midpoints, axis=0)

    total = (
        contact["face"] +
        contact["edge"] +
        contact["corner"]
    )

    marker = trimesh.creation.icosphere(
        subdivisions=3,
        radius=1.0
    )

    marker.apply_translation(junction_center)
    marker.visual.face_colors = [255, 0, 0, 255]

    marker_name = f"J_{name_a}_{name_b}"

    scene.add_geometry(
        marker,
        node_name=marker_name,
        geom_name=marker_name
    )

    summary.append({
        "vessel_a": name_a,
        "vessel_b": name_b,
        "face": contact["face"],
        "edge": contact["edge"],
        "corner": contact["corner"],
        "total": total,
        "contact_midpoint_count": len(all_midpoints),
        "junction_x_mm": float(junction_center[0]),
        "junction_y_mm": float(junction_center[1]),
        "junction_z_mm": float(junction_center[2]),
    })

    print(
        f"{name_a:8s} -- {name_b:8s} | "
        f"{total:4d} contacts | "
        f"center: {junction_center.round(2)} mm"
    )


# --------------------------------------------------
# 6. Export GLB
# --------------------------------------------------

glb_path = OUT_DIR / "case008_junctions.glb"


# Source meshes and junction coordinates are in mm
# glTF/GLB spatial units are meters
mm_to_m = np.diag([0.001, 0.001, 0.001, 1.0])

scene.apply_transform(mm_to_m)

scene.export(str(glb_path))


# --------------------------------------------------
# 7. Export CSV
# --------------------------------------------------

csv_path = OUT_DIR / "junction_summary.csv"

with open(csv_path, "w", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(summary[0].keys())
    )

    writer.writeheader()
    writer.writerows(summary)


# --------------------------------------------------
# 8. Export JSON
# --------------------------------------------------

json_path = OUT_DIR / "junction_summary.json"

with open(json_path, "w") as f:

    json.dump({
        "dataset": "TopCoW 2024",
        "patient_id": "008",
        "coordinate_system": "centered_RAS",
        "coordinate_units": "mm",
        "marker_radius_mm": 0.65,
        "marker_location": "median of inter-label voxel-pair midpoints",
        "junctions": summary
    }, f, indent=4)


# --------------------------------------------------
# 9. Final summary
# --------------------------------------------------

print("\n========================================")
print("DIAGNOSTIC VISUALIZATION COMPLETE")
print("========================================")

print("Vessel meshes:", len(LABELS))
print("Junctions:", len(summary))
print("GLB:", glb_path)
print("CSV:", csv_path)
print("JSON:", json_path)

print("\nOriginal anatomy meshes were not modified.")
print("Existing Isaac Sim scene was not modified.")
