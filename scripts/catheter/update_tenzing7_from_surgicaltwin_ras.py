import argparse
import json
from pathlib import Path

import numpy as np
from pxr import Gf, Usd, UsdGeom, Vt


ROOT = Path(__file__).resolve().parents[2]

DEFAULT_STATE = ROOT / "runtime/topcow_case008_advanced_state.json"
DEFAULT_SCENE = ROOT / "isaac_sim/scenes/topcow_anatomy_aligned_v2.usd"
DEFAULT_OUTPUT = ROOT / "isaac_sim/scenes/topcow_case008_ica_mca_sim.usd"
DEFAULT_META = ROOT / "isaac_sim/anatomy/meshes/anatomy_metadata.json"

CAT_PATH = "/World/Catheter"
MESH_PATH = "/World/Catheter/tenzing7_distal_segment/mesh"

SECTIONS = 96
SOURCE_PROXIMAL_Z_MM = 94.0
SOURCE_DISTAL_Z_MM = 100.0


def ras_to_isaac(points, center_ras):
    """Absolute RAS mm -> centered Isaac coordinates in metres."""
    p = np.asarray(points, dtype=float) - center_ras
    return 0.001 * p


def normalize(v):
    n = np.linalg.norm(v)
    if n < 1e-12:
        raise ValueError("Cannot normalize a zero-length vector")
    return v / n


def rotate_minimal(v, a, b):
    """Rotate vector v by the minimum rotation taking a to b."""
    axis = np.cross(a, b)
    sin_angle = np.linalg.norm(axis)
    cos_angle = np.clip(np.dot(a, b), -1.0, 1.0)

    if sin_angle < 1e-10:
        if cos_angle > 0:
            return v.copy()
        raise ValueError("Adjacent centerline tangents are opposite")

    axis /= sin_angle
    angle = np.arctan2(sin_angle, cos_angle)

    return (
        v * np.cos(angle)
        + np.cross(axis, v) * np.sin(angle)
        + axis * np.dot(axis, v) * (1.0 - np.cos(angle))
    )


def transported_frames(points):
    """Construct smoothly transported cross-section frames."""
    tangents = np.empty_like(points)

    tangents[0] = normalize(points[1] - points[0])
    tangents[-1] = normalize(points[-1] - points[-2])

    for i in range(1, len(points) - 1):
        tangents[i] = normalize(points[i + 1] - points[i - 1])

    reference = np.eye(3)[np.argmin(np.abs(tangents[0]))]
    e1 = normalize(np.cross(reference, tangents[0]))
    e2 = normalize(np.cross(tangents[0], e1))

    frames = [(e1.copy(), e2.copy())]

    for i in range(1, len(points)):
        e1 = rotate_minimal(e1, tangents[i - 1], tangents[i])
        e1 = normalize(e1 - np.dot(e1, tangents[i]) * tangents[i])
        e2 = normalize(np.cross(tangents[i], e1))
        frames.append((e1.copy(), e2.copy()))

    return tangents, frames


def source_radius_profile(source_points):
    """Recover outer and inner radii from the existing Tenzing mesh."""
    z = source_points[:, 2]
    stations = np.unique(np.round(z, 6))

    outer = []
    inner = []

    for station in stations:
        ring = source_points[np.isclose(z, station, atol=1e-5)]
        radii = np.linalg.norm(ring[:, :2], axis=1)
        outer.append(float(radii.max()))
        inner.append(float(radii.min()))

    outer = np.asarray(outer)
    inner = np.asarray(inner)

    if not np.any(np.isclose(stations, SOURCE_DISTAL_Z_MM)):
        raise ValueError("Source mesh has no distal tip station")

    if not np.any(np.isclose(stations, 93.75)):
        raise ValueError("Expected source station at 93.75 mm was not found")

    return stations, outer, inner


def build_swept_mesh(centerline_m, source_points):
    """Sweep the existing hollow distal profile along the solver centerline."""
    segment_lengths = np.linalg.norm(np.diff(centerline_m, axis=0), axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(segment_lengths)))
    total_length_m = float(cumulative[-1])

    if total_length_m <= 0:
        raise ValueError("Exposed centerline has zero length")

    stations, outer_profile, inner_profile = source_radius_profile(source_points)

    # Convert centerline arc-length position to the source mesh's distal
    # 6 mm axial interval (94 mm to 100 mm).
    source_z = SOURCE_PROXIMAL_Z_MM + (
        SOURCE_DISTAL_Z_MM - SOURCE_PROXIMAL_Z_MM
    ) * cumulative / total_length_m

    outer_radii_mm = np.interp(source_z, stations, outer_profile)
    inner_radii_mm = np.interp(source_z, stations, inner_profile)

    if np.any(inner_radii_mm <= 0) or np.any(outer_radii_mm <= inner_radii_mm):
        raise ValueError("Invalid hollow catheter cross-section")

    tangents, frames = transported_frames(centerline_m)
    angles = np.linspace(0.0, 2.0 * np.pi, SECTIONS, endpoint=False)

    vertices_world = []
    normals_world = []

    for center, (e1, e2), ro, ri in zip(
        centerline_m, frames, outer_radii_mm, inner_radii_mm
    ):
        for radius, sign in ((ro, 1.0), (ri, -1.0)):
            for angle in angles:
                radial = np.cos(angle) * e1 + np.sin(angle) * e2
                vertices_world.append(
                    center + (radius * 0.001) * radial
                )
                normals_world.append(sign * radial)

    vertices_world = np.asarray(vertices_world)
    normals_world = np.asarray(normals_world)

    # Connect outer and inner surfaces with hollow quad strips.
    face_counts = []
    face_indices = []

    def index(j, surface, i):
        return j * (2 * SECTIONS) + surface * SECTIONS + (i % SECTIONS)

    for j in range(len(centerline_m) - 1):
        for i in range(SECTIONS):
            # Outer surface
            face_indices.extend([
                index(j, 0, i),
                index(j, 0, i + 1),
                index(j + 1, 0, i + 1),
                index(j + 1, 0, i),
            ])
            face_counts.append(4)

            # Inner surface: reverse winding.
            face_indices.extend([
                index(j, 1, i),
                index(j + 1, 1, i),
                index(j + 1, 1, i + 1),
                index(j, 1, i + 1),
            ])
            face_counts.append(4)

    return (
        vertices_world,
        normals_world,
        face_counts,
        face_indices,
        outer_radii_mm,
        inner_radii_mm,
        total_length_m,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--state", type=Path, default=DEFAULT_STATE)
    parser.add_argument("--scene", type=Path, default=DEFAULT_SCENE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_META)
    args = parser.parse_args()

    if args.output.exists():
        raise FileExistsError(
            f"Output already exists; refusing to overwrite: {args.output}"
        )

    state = json.loads(args.state.read_text())
    metadata = json.loads(args.metadata.read_text())

    center_ras = np.asarray(
        metadata["original_world_center_ras_mm"], dtype=float
    )

    exposed_lps = np.asarray(
        state["exposed_centerline_mm"], dtype=float
    )

    if exposed_lps.ndim != 2 or exposed_lps.shape[1] != 3:
        raise ValueError("Invalid exposed centerline shape")

    if len(exposed_lps) < 3:
        raise ValueError("At least three centerline points are required")

    if not np.all(np.isfinite(exposed_lps)):
        raise ValueError("Non-finite centerline coordinates")

    expected_length = float(state["deployed_length_mm"])
    actual_length = np.linalg.norm(np.diff(exposed_lps, axis=0), axis=1).sum()

    if abs(actual_length - expected_length) > 0.05:
        raise ValueError(
            f"Centerline length {actual_length:.4f} mm does not match "
            f"deployed length {expected_length:.4f} mm"
        )

    centerline_m = ras_to_isaac(exposed_lps, center_ras)

    stage = Usd.Stage.Open(str(args.scene))
    if not stage:
        raise RuntimeError(f"Could not open source scene: {args.scene}")

    mesh_prim = stage.GetPrimAtPath(MESH_PATH)
    if not mesh_prim or not mesh_prim.IsA(UsdGeom.Mesh):
        raise RuntimeError(f"Existing Tenzing mesh not found: {MESH_PATH}")

    source_mesh = UsdGeom.Mesh(mesh_prim)
    source_points = np.asarray(source_mesh.GetPointsAttr().Get(), dtype=float)

    (
        vertices_world,
        normals_world,
        face_counts,
        face_indices,
        outer_radii,
        inner_radii,
        total_length_m,
    ) = build_swept_mesh(centerline_m, source_points)

    # Preserve the existing USD transforms. Convert world-space points back
    # into the existing mesh's local coordinate system.
    cache = UsdGeom.XformCache()
    world_matrix = cache.GetLocalToWorldTransform(mesh_prim)
    world_to_local = world_matrix.GetInverse()

    vertices_local = [
        world_to_local.Transform(Gf.Vec3d(*p))
        for p in vertices_world
    ]

    normals_local = []
    for n in normals_world:
        local_n = world_to_local.TransformDir(Gf.Vec3d(*n))
        local_n.Normalize()
        normals_local.append(local_n)

    mesh = UsdGeom.Mesh(mesh_prim)
    mesh.GetPointsAttr().Set(
        Vt.Vec3fArray([Gf.Vec3f(*p) for p in vertices_local])
    )

    # Keep the USD bounding box synchronized with the generated mesh points.
    local_points_array = np.asarray(
        [[p[0], p[1], p[2]] for p in vertices_local], dtype=float
    )
    extent_min = local_points_array.min(axis=0)
    extent_max = local_points_array.max(axis=0)
    mesh.CreateExtentAttr().Set(
        Vt.Vec3fArray([
            Gf.Vec3f(*extent_min),
            Gf.Vec3f(*extent_max),
        ])
    )

    mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray(face_counts))
    mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray(face_indices))
    mesh.GetSubdivisionSchemeAttr().Set(UsdGeom.Tokens.none)
    mesh.GetOrientationAttr().Set(UsdGeom.Tokens.rightHanded)
    mesh.CreateNormalsAttr().Set(
        Vt.Vec3fArray([Gf.Vec3f(*n) for n in normals_local])
    )
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)

    args.output.parent.mkdir(parents=True, exist_ok=True)

    if not stage.GetRootLayer().Export(str(args.output)):
        raise RuntimeError("Failed to export new USD scene")

    # Reopen the exported scene and validate the resulting mesh.
    check_stage = Usd.Stage.Open(str(args.output))
    if not check_stage:
        raise RuntimeError("Exported USD could not be reopened")

    check_prim = check_stage.GetPrimAtPath(MESH_PATH)
    check_mesh = UsdGeom.Mesh(check_prim)

    check_points = np.asarray(check_mesh.GetPointsAttr().Get(), dtype=float)
    check_extent = np.asarray(check_mesh.GetExtentAttr().Get(), dtype=float)

    expected_extent = np.stack([
        check_points.min(axis=0),
        check_points.max(axis=0),
    ])

    extent_error = float(np.max(np.abs(check_extent - expected_extent)))
    if extent_error > 1e-5:
        raise RuntimeError(
            f"Exported USD extent mismatch: max error {extent_error}"
        )

    check_counts = list(check_mesh.GetFaceVertexCountsAttr().Get())
    check_indices = list(check_mesh.GetFaceVertexIndicesAttr().Get())

    if len(check_points) != len(vertices_local):
        raise RuntimeError("Exported vertex count mismatch")

    if len(check_counts) != len(face_counts):
        raise RuntimeError("Exported face count mismatch")

    if len(check_indices) != len(face_indices):
        raise RuntimeError("Exported face index count mismatch")

    if max(check_indices) >= len(check_points):
        raise RuntimeError("Exported mesh contains invalid face indices")

    print("\n========== TENZING 7 PATIENT-SPECIFIC UPDATE ==========")
    print("Source scene:", args.scene)
    print("Output scene:", args.output)
    print("Solver time:", state["time_s"], "s")
    print("Fed length:", state["fed_mm"], "mm")
    print("Deployed length:", expected_length, "mm")
    print("Centerline points:", len(centerline_m))
    print("Swept vertices:", len(check_points))
    print("Swept quad faces:", len(check_counts))
    print("Cross-section angular samples:", SECTIONS)
    print("Outer radius range (mm):",
          round(float(outer_radii.min()), 4),
          "to", round(float(outer_radii.max()), 4))
    print("Inner radius range (mm):",
          round(float(inner_radii.min()), 4),
          "to", round(float(inner_radii.max()), 4))
    print("Centerline length (mm):", round(total_length_m * 1000, 4))
    print("Tip (Isaac m):", centerline_m[-1].tolist())
    print("USD reopen validation: PASSED")
    print("Extent validation: PASSED")
    print("Extent max error:", extent_error)
    print("Original scene and source mesh: unchanged")


if __name__ == "__main__":
    main()
