"""Audit the BA-to-PCA junction using the grid encoded by the marching-cubes OBJs."""

import argparse
import csv
import json
from collections import deque
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
NAMES = ("BA", "R_PCA", "L_PCA")
OFFSETS = np.concatenate((np.eye(3, dtype=int), -np.eye(3, dtype=int)))


def read_crossings(path, metadata):
    with path.open() as obj:
        vertices = np.array([line.split()[1:4] for line in obj if line.startswith("v ")],
                            dtype=float)
    ras = vertices + metadata["original_world_center_ras_mm"]
    affine = np.asarray(metadata["voxel_to_ras_affine"])
    grid = np.linalg.solve(affine[:3, :3], (ras - affine[:3, 3]).T).T * 2
    doubled = np.rint(grid).astype(int)
    # Lewiner marching cubes can also emit vertices inside ambiguous cells.
    # Only edge midpoints encode transitions between neighboring voxels.
    on_grid = np.all(np.abs(grid - doubled) <= 1e-4, axis=1)
    on_edge = on_grid & (np.count_nonzero(doubled % 2, axis=1) == 1)
    return np.unique(doubled[on_edge], axis=0)


def recover_mask(crossings, origin, shape):
    local = crossings - 2 * origin
    x_edges = local[local[:, 0] % 2 == 1] // 2
    transitions = np.zeros(shape, dtype=bool)
    x_edges[:, 0] += 1
    transitions[tuple(x_edges.T)] = True
    mask = (np.cumsum(transitions, axis=0) % 2).astype(bool)
    for axis in range(3):
        sections = np.moveaxis(mask, axis, 0)
        if sections[0].any() or sections[-1].any():
            raise ValueError("Recovered mask reaches the padded grid boundary")
        actual = 2 * np.argwhere(np.diff(mask, axis=axis))
        actual[:, axis] += 1
        expected = local[local[:, axis] % 2 == 1]
        if {tuple(edge) for edge in actual} != {tuple(edge) for edge in expected}:
            raise ValueError(f"Recovered edges disagree with OBJ along axis {axis}")
    return mask


def connected_from(seed, mask):
    pending = deque([seed])
    visited = {seed}
    while pending:
        point = np.array(pending.popleft())
        for offset in OFFSETS:
            neighbor = tuple(point + offset)
            if neighbor not in visited and mask[neighbor]:
                visited.add(neighbor)
                pending.append(neighbor)
    return tuple(np.asarray(sorted(visited)).T)


def interface_face_count(first, second):
    count = 0
    for axis in range(3):
        a = np.moveaxis(first, axis, 0)
        b = np.moveaxis(second, axis, 0)
        count += np.count_nonzero(a[:-1] & b[1:]) + np.count_nonzero(b[:-1] & a[1:])
    return int(count)


def audit(mesh_path=None):
    mesh_dir = ROOT / "isaac_sim/anatomy/meshes"
    metadata = json.loads((mesh_dir / "anatomy_metadata.json").read_text())
    crossings = {name: read_crossings(mesh_dir / f"{name}.obj", metadata)
                 for name in NAMES}
    all_edges = np.concatenate(list(crossings.values())) // 2
    origin = all_edges.min(axis=0) - 2
    shape = tuple(all_edges.max(axis=0) - origin + 3)
    masks = {name: recover_mask(edges, origin, shape) for name, edges in crossings.items()}
    counts = {name: int(mask.sum()) for name, mask in masks.items()}
    expected_counts = {name: metadata["meshes"][name]["voxel_count"] for name in NAMES}
    if counts != expected_counts:
        raise ValueError(f"Voxel counts disagree with metadata: {counts}")
    if np.any(np.sum(list(masks.values()), axis=0) > 1):
        raise ValueError("Recovered vessel labels overlap")

    union = np.logical_or.reduce(list(masks.values()))
    reachable = connected_from(tuple(np.argwhere(masks["BA"])[0]), union)
    with (ROOT / "diagnostics/junctions/junction_summary.csv").open() as summary:
        expected_faces = {row["vessel_b"]: int(row["face"]) for row in csv.DictReader(summary)
                          if row["vessel_a"] == "BA"}
    interfaces = {name: interface_face_count(masks["BA"], masks[name]) for name in NAMES[1:]}
    if any(count != expected_faces[name] for name, count in interfaces.items()):
        raise ValueError(f"BA interface counts disagree with junction summary: {interfaces}")
    connected = {name: int(mask[reachable].sum()) for name, mask in masks.items()}
    if connected != counts:
        raise ValueError(f"Some vessel voxels are disconnected from BA: {connected}")
    report = {
        "case": "TopCoW 8",
        "input": "Per-vessel marching-cubes OBJs and source affine",
        "spacing_mm": metadata["voxel_spacing_mm"],
        "grid_boundaries_verified_axes": [0, 1, 2],
        "recovered_voxel_counts": counts,
        "ba_interface_shared_voxel_faces": interfaces,
        "ba_connected_voxel_counts": connected,
        "union_voxel_count": int(union.sum()),
        "catheter_outcome": "not tested",
    }
    if mesh_path is not None:
        report["collision_surface"] = export_surface(mesh_path, masks, union, origin, metadata)
    return report


def edge_counts(faces):
    edges = np.vstack((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    return np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)


def export_surface(path, masks, union, origin, metadata):
    from skimage.measure import marching_cubes

    vertices, faces, _, _ = marching_cubes(union.astype(np.float32), 0.5,
                                            allow_degenerate=False)
    affine = np.asarray(metadata["voxel_to_ras_affine"])
    offset = affine[:3, 3] - metadata["original_world_center_ras_mm"]
    vertices_m = ((vertices + origin) @ affine[:3, :3].T + offset) * 1e-3
    closed_edges = edge_counts(faces)[1]
    if np.any(closed_edges != 2):
        raise ValueError("Joined collision wall does not have a watertight edge topology")
    triangles = vertices_m[faces]
    signed_volume = np.einsum("ij,ij->i", triangles[:, 0],
                              np.cross(triangles[:, 1], triangles[:, 2])).sum() / 6
    if np.isclose(signed_volume, 0, atol=1e-16, rtol=0):
        raise ValueError("Unable to determine collision wall orientation")
    if signed_volume < 0:
        faces = faces[:, ::-1]

    # Use the same inferior planar inlet cut as the BA-only contact scene.
    on_cap = np.isclose(vertices_m[:, 2], vertices_m[:, 2].min(), atol=1e-7, rtol=0)
    cap = on_cap[faces].all(axis=1)
    faces_closed = faces
    faces = faces[~cap]
    edges, counts = edge_counts(faces)
    boundary = edges[counts == 1]
    neighbors = {}
    for first, second in boundary:
        neighbors.setdefault(first, set()).add(second)
        neighbors.setdefault(second, set()).add(first)
    if not len(boundary) or np.any(counts > 2) or any(len(ns) != 2 for ns in neighbors.values()):
        raise ValueError("Unexpected collision wall boundary after the inlet cut")
    visited = set()
    pending = [next(iter(neighbors))]
    while pending:
        vertex = pending.pop()
        if vertex not in visited:
            visited.add(vertex)
            pending.extend(neighbors[vertex] - visited)
    expected_inlet = json.loads((ROOT / "diagnostics/mahmoud_contact_geometry.json").read_text())["inlet"]
    if len(visited) != len(boundary) or len(boundary) != expected_inlet["boundary_edges"]:
        raise ValueError("Joined wall does not have the baseline inlet topology")

    labels = sum(mask.astype(np.uint8) * index for index, mask in enumerate(masks.values(), 1))
    np.savez_compressed(path, vertices_m=vertices_m, faces=faces, faces_closed=faces_closed, labels=labels,
                        origin=origin, ras_linear=affine[:3, :3], ras_offset_mm=offset)
    return {
        "surface_triangles": len(faces),
        "inlet_triangles_removed": int(cap.sum()),
        "inlet_boundary_edges": len(boundary),
        "inlet_boundary_loops": 1,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--mesh", type=Path, help="Save the joined collision mesh and voxel labels")
    args = parser.parse_args()
    report = json.dumps(audit(args.mesh), indent=2) + "\n"
    if args.out:
        args.out.write_text(report)
    print(report, end="")
