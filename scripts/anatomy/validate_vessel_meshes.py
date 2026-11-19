from pathlib import Path
import trimesh
import numpy as np

ROOT = Path.home() / "catmapgen"
MESH_DIR = ROOT / "isaac_sim/anatomy/meshes"

mesh_files = sorted(MESH_DIR.glob("*.obj"))

print("=" * 100)
print("TOPCOW VESSEL MESH VALIDATION")
print("=" * 100)

print(f"\nMeshes found: {len(mesh_files)}")

for path in mesh_files:
    mesh = trimesh.load(path, force="mesh", process=False)

    components = mesh.split(only_watertight=False)

    areas = mesh.area_faces
    degenerate = np.count_nonzero(areas < 1e-10)

    bounds = mesh.bounds
    dimensions = bounds[1] - bounds[0]

    print("\n" + "-" * 80)
    print(f"VESSEL: {path.stem}")
    print("-" * 80)

    print("Vertices:", len(mesh.vertices))
    print("Faces:", len(mesh.faces))
    print("Connected components:", len(components))
    print("Watertight:", mesh.is_watertight)
    print("Winding consistent:", mesh.is_winding_consistent)
    print("Degenerate faces:", degenerate)
    print("Euler characteristic:", mesh.euler_number)

    print("Dimensions (mm):",
          np.round(dimensions, 3).tolist())

    print("Bounding box min (mm):",
          np.round(bounds[0], 3).tolist())

    print("Bounding box max (mm):",
          np.round(bounds[1], 3).tolist())

    if mesh.is_watertight:
        print("Signed volume (mm^3):", round(float(mesh.volume), 6))

print("\n" + "=" * 100)
print("VALIDATION COMPLETED")
print("=" * 100)
