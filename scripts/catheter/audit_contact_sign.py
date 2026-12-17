"""Resolve opposing contact signs on the closed Case 008 mesh by solid angle.

Run with sweep_python.sh, passing the experiment directory and junction.npz.
The original CSV is read-only. This reports disagreements, never relabels trials.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import warp as wp

from run_sensitivity import STEP, digest, make_mesh, measure_clearance, ray_gap


def winding_at(x, triangles):
    """Sum oriented solid angles over all faces. Inside gives magnitude near 1."""
    a, b, c = (triangles - x).transpose(1, 0, 2)
    la, lb, lc = [np.linalg.norm(v, axis=1) for v in (a, b, c)]
    def dot(u, v):
        return np.einsum("ij,ij->i", u, v)
    num = dot(a, np.cross(b, c))
    den = la * lb * lc + dot(a, b) * lc + dot(b, c) * la + dot(c, a) * lb
    return float(np.arctan2(num, den).sum() / (2 * np.pi))


def check_run(path, mesh, triangles, origin, basis, z_min):
    with np.load(path) as trial:
        frames = trial["frames"]
        radii = trial["radii_m"]
        mm = trial["command_mm"]
    # Use exactly the rounded vertices supplied to Warp for the winding test.
    count = disagree = outside = ray_wrong = normal_wrong = 0
    minimum = np.inf
    first = np.inf
    for u in np.arange(9) / 8:
        p = frames[:, :-1] * (1-u) + frames[:, 1:] * u
        r = radii[:-1] * (1-u) + radii[1:] * u
        i, j = np.where(p @ basis[2] + origin[2] >= z_min + STEP)
        if u == 1:  # Include the last node once without double-counting others.
            i = i[j == frames.shape[1]-2]
            j = np.full_like(i, frames.shape[1]-2)
        if not len(i):
            continue
        count += len(i)
        pos = wp.array(p[i, j], dtype=wp.vec3, device="cuda")
        sizes = wp.array(r[j], dtype=float, device="cuda")
        out = wp.empty(len(i), dtype=float, device="cuda")
        def measure(kernel):
            wp.launch(kernel, dim=len(i), device="cuda", inputs=[mesh.id, pos, sizes, out])
            return out.numpy().copy() * 1000
        normal, ray = measure(measure_clearance), measure(ray_gap)
        resolved = ray.copy()
        for k in np.flatnonzero(np.abs(normal - ray) > 1e-3):
            disagree += 1
            winding = abs(winding_at(p[i[k], j[k]], triangles))
            if min(abs(winding-1), abs(winding)) > 0.01:
                raise ValueError(f"Ambiguous winding of {winding} at {path.name}, frame {i[k]}")
            inside = winding > 0.5
            outside += int(not inside)
            radius = r[j[k]] * 1000
            ray_wrong += int((ray[k] + radius > 0) != inside)
            normal_wrong += int((normal[k] + radius > 0) != inside)
            resolved[k] = (1 if inside else -1) * abs(ray[k] + radius) - radius
        minimum = min(minimum, float(resolved.min()))
        bad = resolved < -0.05
        if bad.any():
            first = min(first, float(mm[i[bad][0]]))
    return dict(run=path.stem, samples=count, disagreements=disagree, outside_on_disagreement=outside,
                ray_wrong=ray_wrong, normal_wrong=normal_wrong, min_gap_mm=minimum,
                first_gap_failure_mm=first if np.isfinite(first) else None)


def main(folder, mesh_path):
    meta = json.loads((folder / "manifest.json").read_text())
    if digest(mesh_path) != meta["mesh_sha256"]:
        raise ValueError("Mesh hash differs from the experiment")
    origin = np.array(meta["pose_origin_m"])
    basis = np.array(meta["basis"])
    with np.load(mesh_path) as data:
        z_min = data["vertices_m"][:, 2].min()
        vertices = ((data["vertices_m"] - origin) @ basis).astype(np.float32)
        mesh = make_mesh(vertices, data["faces_closed"])
        triangles = vertices[data["faces_closed"].reshape(-1, 3)].astype(np.float64)
    results = []
    with (folder / "summary.csv").open() as f:
        for row in csv.DictReader(f):
            result = check_run(folder / (row["run"] + ".npz"), mesh, triangles, origin, basis, z_min)
            print(result, flush=True)
            results.append(result)
    with (folder / "sign_audit.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
