import trimesh
import numpy as np
from pathlib import Path

path = Path.home() / "catmapgen/isaac_sim/anatomy/meshes/Acom.obj"
mesh = trimesh.load(str(path), force="mesh", process=False)

center = mesh.bounds.mean(axis=0)

axes = {
    "X": np.array([1., 0., 0.]),
    "Y": np.array([0., 1., 0.]),
    "Z": np.array([0., 0., 1.])
}

print("\nACOM FULL SLICE SWEEP")
print("=" * 55)

for name, normal in axes.items():

    axis = {"X": 0, "Y": 1, "Z": 2}[name]
    lo, hi = mesh.bounds[:, axis]

    positions = np.linspace(lo + 0.05, hi - 0.05, 15)

    print(f"\n{name}-normal slices:")

    for position in positions:

        origin = center.copy()
        origin[axis] = position

        section = mesh.section(
            plane_origin=origin,
            plane_normal=normal
        )

        if section is None:
            print(f"  {position:7.3f} mm : no intersection")
            continue

        paths = section.discrete

        closed = sum(
            np.linalg.norm(p[0] - p[-1]) < 1e-5
            for p in paths
        )

        print(
            f"  {position:7.3f} mm : "
            f"paths={len(paths)}, closed={closed}"
        )

print("\nOriginal mesh unchanged.")
