from pathlib import Path

import trimesh
import numpy as np
import matplotlib.pyplot as plt


# ---------------------------------------------
# Paths
# ---------------------------------------------

ROOT = Path.home() / "catmapgen"

mesh_path = ROOT / "isaac_sim/anatomy/meshes/Acom.obj"
output_path = ROOT / "diagnostics/junctions/acom_cross_sections.png"


# ---------------------------------------------
# Load mesh
# ---------------------------------------------

mesh = trimesh.load(
    str(mesh_path),
    force="mesh",
    process=False
)

# Temporary orientation correction
m = mesh.copy()

if m.volume < 0:
    m.invert()

center = m.bounds.mean(axis=0)


# ---------------------------------------------
# Calculate central sections
# ---------------------------------------------

axes = [
    ("X-normal (YZ plane)", [1, 0, 0], [1, 2]),
    ("Y-normal (XZ plane)", [0, 1, 0], [0, 2]),
    ("Z-normal (XY plane)", [0, 0, 1], [0, 1])
]

sections = []

for name, normal, projection in axes:

    section = m.section(
        plane_origin=center,
        plane_normal=normal
    )

    sections.append((name, section, projection))


# ---------------------------------------------
# Plot
# ---------------------------------------------

fig = plt.figure(figsize=(12, 10))

for i, (name, section, projection) in enumerate(sections):

    ax = fig.add_subplot(2, 2, i + 1)

    ax.set_title(name)

    if section is None:
        ax.text(0.5, 0.5, "No intersection",
                ha="center", va="center")
        continue

    for path in section.discrete:

        points = path[:, projection]

        ax.plot(
            points[:, 0],
            points[:, 1],
            linewidth=2
        )

        ax.scatter(
            points[:, 0],
            points[:, 1],
            s=8
        )

    ax.set_xlabel(
        ["X", "Y", "Z"][projection[0]] + " (mm)"
    )

    ax.set_ylabel(
        ["X", "Y", "Z"][projection[1]] + " (mm)"
    )

    ax.set_aspect("equal")
    ax.grid(True)


# ---------------------------------------------
# 3D mesh
# ---------------------------------------------

ax3d = fig.add_subplot(2, 2, 4, projection="3d")

vertices = m.vertices
faces = m.faces

ax3d.plot_trisurf(
    vertices[:, 0],
    vertices[:, 1],
    vertices[:, 2],
    triangles=faces,
    alpha=0.75
)

ax3d.set_title("Original Acom surface mesh")
ax3d.set_xlabel("X (mm)")
ax3d.set_ylabel("Y (mm)")
ax3d.set_zlabel("Z (mm)")

fig.suptitle(
    "TopCoW Case 008  Acom Geometry Inspection",
    fontsize=14
)

plt.tight_layout()
plt.savefig(output_path, dpi=200)
plt.close()

print("Visualization saved:", output_path)
print("Original OBJ unchanged.")
