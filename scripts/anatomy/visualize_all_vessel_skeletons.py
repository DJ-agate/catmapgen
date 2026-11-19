import json
from pathlib import Path

import nibabel as nib
import numpy as np
import trimesh
from scipy.ndimage import convolve
from skimage.morphology import skeletonize


ROOT = Path(__file__).resolve().parents[2]

SEG_PATH = (
    Path.home() / "datasets/topcow/case008/topcow_ct_008.nii.gz"
)

META_PATH = (
    ROOT / "isaac_sim/anatomy/meshes/anatomy_metadata.json"
)

MESH_DIR = ROOT / "isaac_sim/anatomy/meshes"

OUTPUT_DIR = ROOT / "diagnostics/junctions"
OUTPUT_PATH = OUTPUT_DIR / "all_vessel_skeletons.glb"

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

# Distinct colors for each vessel
COLORS = {
    "BA":     [220, 70, 70, 255],
    "R_PCA":  [70, 130, 230, 255],
    "L_PCA":  [80, 190, 230, 255],
    "R_ICA":  [230, 150, 50, 255],
    "R_MCA":  [180, 90, 210, 255],
    "L_ICA":  [220, 190, 60, 255],
    "L_MCA":  [80, 190, 120, 255],
    "R_Pcom": [180, 120, 80, 255],
    "L_Pcom": [120, 170, 100, 255],
    "Acom":   [240, 100, 160, 255],
    "R_ACA":  [100, 100, 220, 255],
    "L_ACA":  [100, 210, 180, 255],
}

# GLB geometry is exported in meters
MM_TO_M = 0.001

# Visual dimensions
SKELETON_RADIUS_MM = 0.12
ENDPOINT_RADIUS_MM = 0.45
ENDPOINT_COLOR = [255, 220, 30, 255]


def make_cylinder_between(p1, p2, radius, color):
    direction = p2 - p1
    length = np.linalg.norm(direction)

    if length < 1e-8:
        return None

    cylinder = trimesh.creation.cylinder(
        radius=radius * MM_TO_M,
        height=length * MM_TO_M,
        sections=8,
    )

    midpoint = (p1 + p2) / 2.0
    transform = trimesh.geometry.align_vectors(
        [0, 0, 1], direction
    )

    if transform is None:
        return None

    transform[:3, 3] = midpoint * MM_TO_M
    cylinder.apply_transform(transform)
    cylinder.visual.face_colors = color

    return cylinder


def main():
    print("Loading segmentation and metadata...")

    img = nib.load(SEG_PATH)
    data = img.get_fdata().astype(np.uint8)
    affine = img.affine

    metadata = json.loads(META_PATH.read_text())
    center = np.asarray(
        metadata["original_world_center_ras_mm"],
        dtype=float,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    scene = trimesh.Scene()

    kernel = np.ones((3, 3, 3), dtype=np.int32)
    kernel[1, 1, 1] = 0

    total_skeleton_voxels = 0
    total_endpoints = 0

    print("\n========== VESSEL SKELETON EXTRACTION ==========")

    for label, name in LABELS.items():
        mask = data == label

        if not np.any(mask):
            print(f"WARNING: {name} label not found")
            continue

        skeleton = skeletonize(mask)
        indices = np.argwhere(skeleton)

        if len(indices) == 0:
            print(f"WARNING: Empty skeleton for {name}")
            continue

        # Convert skeleton voxel coordinates to centered RAS mm
        points_mm = (
            nib.affines.apply_affine(affine, indices) - center
        )

        # Calculate 26-neighbour degree
        degree = convolve(
            skeleton.astype(np.int32),
            kernel,
            mode="constant",
            cval=0,
        )

        endpoints = np.argwhere(
            skeleton & (degree == 1)
        )

        endpoint_points_mm = (
            nib.affines.apply_affine(affine, endpoints) - center
        )

        color = COLORS[name]

        # Add original vessel surface
        mesh_path = MESH_DIR / f"{name}.obj"

        if mesh_path.exists():
            vessel_mesh = trimesh.load(
                mesh_path,
                force="mesh",
                process=False,
            )

            vessel_mesh.apply_scale(MM_TO_M)
            vessel_mesh.visual.face_colors = [
                color[0], color[1], color[2], 65
            ]

            scene.add_geometry(
                vessel_mesh,
                geom_name=f"{name}_surface",
            )

        # Add skeleton edges
        coordinate_to_index = {
            tuple(idx): i for i, idx in enumerate(indices)
        }

        skeleton_parts = []

        for i, idx in enumerate(indices):
            x, y, z = idx

            # Check all 26 neighbouring voxels
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        if dx == 0 and dy == 0 and dz == 0:
                            continue

                        neighbour = (x + dx, y + dy, z + dz)
                        j = coordinate_to_index.get(neighbour)

                        # Add each undirected edge only once
                        if j is None or j <= i:
                            continue

                        cylinder = make_cylinder_between(
                            points_mm[i],
                            points_mm[j],
                            SKELETON_RADIUS_MM,
                            color,
                        )

                        if cylinder is not None:
                            skeleton_parts.append(cylinder)

        if skeleton_parts:
            skeleton_mesh = trimesh.util.concatenate(
                skeleton_parts
            )

            scene.add_geometry(
                skeleton_mesh,
                geom_name=f"{name}_skeleton",
            )

        # Add endpoint spheres
        endpoint_parts = []

        for point in endpoint_points_mm:
            sphere = trimesh.creation.icosphere(
                subdivisions=2,
                radius=ENDPOINT_RADIUS_MM * MM_TO_M,
            )

            sphere.apply_translation(point * MM_TO_M)
            sphere.visual.face_colors = ENDPOINT_COLOR

            endpoint_parts.append(sphere)

        if endpoint_parts:
            endpoint_mesh = trimesh.util.concatenate(
                endpoint_parts
            )

            scene.add_geometry(
                endpoint_mesh,
                geom_name=f"{name}_endpoints",
            )

        total_skeleton_voxels += len(indices)
        total_endpoints += len(endpoints)

        print(
            f"{name:<10} "
            f"skeleton voxels: {len(indices):<5} "
            f"endpoints: {len(endpoints)}"
        )

        for point in endpoint_points_mm:
            print("    Endpoint centered RAS (mm):",
                  np.round(point, 3))

    print("\n========== EXPORT ==========")

    scene.export(OUTPUT_PATH)

    print("Output:", OUTPUT_PATH)
    print("Total skeleton voxels:", total_skeleton_voxels)
    print("Total endpoints:", total_endpoints)
    print("Coordinate system: centered RAS")
    print("GLB units: meters")
    print("Endpoint markers: yellow")
    print("Skeleton colors: vessel-specific")
    print("\nVisualization export complete.")


if __name__ == "__main__":
    main()
