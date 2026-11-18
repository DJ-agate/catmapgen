import json
from pathlib import Path

import numpy as np
import trimesh


ROOT = Path(__file__).resolve().parents[2]

CONFIG_PATH = ROOT / "isaac_sim/catheter/tenzing7_config.json"
OUTPUT_PATH = ROOT / "isaac_sim/catheter/meshes/tenzing7_distal_segment.obj"


def create_hollow_tapered_catheter(config):
    reference = config["regulatory_reference"]
    documented = config["documented"]
    assumptions = config["assumptions"]

    total_length = float(assumptions["simulation_segment_length_mm"])
    taper_length = float(documented["distal_taper_length_mm"])

    outer_radius = float(reference["shaft_outer_diameter_mm"]) / 2
    inner_radius = float(reference["shaft_inner_diameter_mm"]) / 2
    tip_outer_radius = float(
        assumptions["distal_tip_outer_diameter_mm"]
    ) / 2

    shaft_length = total_length - taper_length

    if not 0 < taper_length < total_length:
        raise ValueError("Invalid taper or total length")

    if not 0 < inner_radius < tip_outer_radius < outer_radius:
        raise ValueError("Invalid lumen or distal tip diameter")

    # Axial stations: proximal shaft to distal tip
    sections = 96
    rings = 32

    z_values = np.linspace(0.0, total_length, rings + 1)
    outer_radii = np.full(rings + 1, outer_radius)

    taper_mask = z_values >= shaft_length
    taper_fraction = (
        (z_values[taper_mask] - shaft_length) / taper_length
    )

    outer_radii[taper_mask] = (
        outer_radius
        + taper_fraction * (tip_outer_radius - outer_radius)
    )

    inner_radii = np.full(rings + 1, inner_radius)

    angles = np.linspace(0, 2 * np.pi, sections, endpoint=False)

    vertices = []

    # Outer and inner circular rings at every axial station
    for z, ro, ri in zip(z_values, outer_radii, inner_radii):
        for radius in (ro, ri):
            for angle in angles:
                vertices.append([
                    radius * np.cos(angle),
                    radius * np.sin(angle),
                    z
                ])

    vertices = np.asarray(vertices)
    faces = []

    # Connect adjacent rings
    for j in range(rings):
        for surface in (0, 1):
            base = (j * 2 + surface) * sections
            next_base = ((j + 1) * 2 + surface) * sections

            for i in range(sections):
                ni = (i + 1) % sections

                if surface == 0:
                    faces.append([
                        base + i, base + ni,
                        next_base + ni, next_base + i
                    ])
                else:
                    faces.append([
                        base + i, next_base + i,
                        next_base + ni, base + ni
                    ])

    # Proximal annular face; distal end remains open

    mesh = trimesh.Trimesh(
        vertices=vertices,
        faces=np.asarray(faces),
        process=True
    )

    mesh.export(OUTPUT_PATH)

    return mesh, shaft_length, taper_length


def main():
    with open(CONFIG_PATH, "r") as f:
        config = json.load(f)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    mesh, shaft_length, taper_length = (
        create_hollow_tapered_catheter(config)
    )

    print("\n========== TENZING 7 GEOMETRY ==========")
    print("Output:", OUTPUT_PATH)
    print("Shaft length:", shaft_length, "mm")
    print("Taper length:", taper_length, "mm")
    print("Total length:", shaft_length + taper_length, "mm")
    print("Vertices:", len(mesh.vertices))
    print("Faces:", len(mesh.faces))
    print("Bounds (mm):")
    print(mesh.bounds)
    print("Watertight:", mesh.is_watertight)
    print("Units: millimetres")
    print("\nGeometry generation complete.")


if __name__ == "__main__":
    main()
