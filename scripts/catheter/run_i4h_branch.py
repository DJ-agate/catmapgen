"""Run an exploratory single-axis TopCoW 8 BA-to-PCA insertion and control."""

import argparse
import json
from pathlib import Path

import numpy as np
import warp as wp

from audit_topcow8_branch import NAMES, ROOT
from run_i4h_taper import run_rod, world_basis


@wp.kernel
def measure_clearance(mesh: wp.uint64, points: wp.array(dtype=wp.vec3),
                      radii: wp.array(dtype=float), gaps: wp.array(dtype=float)):
    index = wp.tid()
    query = wp.mesh_query_point_sign_normal(mesh, points[index], 0.2)
    gaps[index] = -1.0
    if query.result:
        surface = wp.mesh_eval_position(mesh, query.face, query.u, query.v)
        gaps[index] = -query.sign * wp.length(surface - points[index]) - radii[index]


def make_mesh(vertices, faces):
    return wp.Mesh(points=wp.array(np.ascontiguousarray(vertices), dtype=wp.vec3, device="cuda"),
                   indices=wp.array(np.ascontiguousarray(faces.ravel()), dtype=wp.int32,
                                    device="cuda"))


def evaluate(frames, command, corrections, radii, step_size, closed_mesh, origin, basis, data):
    if not np.isfinite(frames).all():
        raise RuntimeError("The catheter solver produced nonfinite positions")
    world = frames @ basis.T + origin
    tips_mm = world[:, -1] * 1000
    grid = np.linalg.solve(data["ras_linear"], (tips_mm - data["ras_offset_mm"]).T).T
    ijk = np.rint(grid - data["origin"]).astype(int)
    valid = np.all((ijk >= 0) & (ijk < data["labels"].shape), axis=1)
    labels = np.zeros(len(tips_mm), dtype=int)
    labels[valid] = data["labels"][tuple(ijk[valid].T)]

    # Use a closed mesh for signed clearance. Exclude nodes within 1 mm of
    # the inlet plane, where the evaluation cap would create artificial contact.
    evaluated = world[:, :, 2] >= data["vertices_m"][:, 2].min() + 0.001
    indices = np.nonzero(evaluated)
    gaps = np.full(evaluated.shape, np.nan)
    if evaluated.any():
        points = wp.array(frames[indices], dtype=wp.vec3, device="cuda")
        sizes = wp.array(radii[indices[1]], dtype=float, device="cuda")
        measured = wp.empty(len(indices[0]), dtype=float, device="cuda")
        wp.launch(measure_clearance, dim=len(indices[0]), device="cuda",
                  inputs=[closed_mesh.id, points, sizes, measured])
        gaps[indices] = measured.numpy() * 1000
    tolerance_mm = 0.05
    node_violations = gaps < -tolerance_mm
    length_errors = np.abs(np.linalg.norm(np.diff(frames, axis=1), axis=2) - step_size)
    max_error_mm = length_errors.max(axis=1) * 1000
    invalid_clearance = np.any(node_violations, axis=1)
    invalid_length = max_error_mm > 0.10
    # A tip sample after any earlier model violation cannot establish reachability.
    valid_history = ~np.logical_or.accumulate(invalid_clearance | invalid_length)
    first_invalid = np.flatnonzero(~valid_history)
    first_length = np.flatnonzero(invalid_length)
    branches = {}
    for label, name in enumerate(NAMES[1:], 2):
        sampled = (labels == label) & evaluated[:, -1]
        cleared = sampled & valid_history
        consecutive = np.flatnonzero(np.convolve(cleared.astype(int), np.ones(5, dtype=int),
                                                 mode="valid") == 5)
        branches[name] = {
            "tip_samples_in_branch": int(sampled.sum()),
            "valid_samples": int(cleared.sum()),
            "first_five_valid_samples_start_mm": (
                float(command[consecutive[0]] * 1000) if len(consecutive) else None
            ),
        }

    report = {
        "initial_tip_axial_from_inlet_mm": float(frames[0, -1, 0] * 1000),
        "final_tip_axial_from_inlet_mm": float(frames[-1, -1, 0] * 1000),
        "final_tip_ras_mm": tips_mm[-1].tolist(),
        "final_tip_voxel_label": ("background", *NAMES)[labels[-1]],
        "max_segment_length_error_mm": float(length_errors.max() * 1000),
        "max_wall_projection_mm": float(corrections.max() * 1000),
        "frames_with_node_clearance_violation": int(invalid_clearance.sum()),
        "frames_with_segment_length_violation": int(invalid_length.sum()),
        "first_segment_length_violation_at_command_mm": (
            float(command[first_length[0]] * 1000) if len(first_length) else None
        ),
        "first_invalid_at_command_mm": (
            float(command[first_invalid[0]] * 1000) if len(first_invalid) else None
        ),
        "min_evaluated_node_clearance_mm": float(np.nanmin(gaps)) if evaluated.any() else None,
        "branches": branches,
    }
    return report, labels, gaps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fixed-guide", action="store_true", help="Use the original fixed-node guide")
    parser.add_argument("--contact-length-iterations", type=int, default=128,
                        help="Alternate rod length and wall projections per step (default: %(default)s)")
    args = parser.parse_args()
    if args.contact_length_iterations < 0:
        parser.error("--contact-length-iterations must be nonnegative")
    args.out.mkdir(parents=True, exist_ok=True)
    geometry = json.loads((ROOT / "diagnostics/mahmoud_contact_geometry.json").read_text())
    params = geometry["config"]
    basis = world_basis(np.asarray(geometry["direction"]))
    origin = np.asarray(geometry["tip_position_m"]) + 0.001 * basis[:, 0]
    length = params["length_m"]
    samples = np.linspace(0, length, 101)
    tip_weight = np.clip((samples - length + params["taper_length_m"])
                         / params["taper_length_m"], 0, 1)
    radii = np.asarray((1 - tip_weight) * params["shaft_radius_m"] +
                       tip_weight * params["tip_radius_m"], dtype=np.float32)
    advance_m, steps = 0.030, 1440
    report = {
        "case": "TopCoW 8, basilar and posterior cerebral arteries",
        "root_advance_mm": advance_m * 1000,
        "steps": steps,
        "contact_length_iterations": args.contact_length_iterations,
        "clearance_violation_tolerance_mm": 0.05,
        "segment_length_tolerance_mm": 0.10,
        "guide": "fixed-node baseline" if args.fixed_guide else "release nodes at nominal guide exit",
        "criterion": ("Five consecutive branch-labeled tip samples before any clearance or "
                      "segment-length violation"),
        "scope": "Exploratory axial insertion, provisional catheter mechanics, sampled node clearance",
    }
    with np.load(args.mesh) as data:
        vertices = (data["vertices_m"] - origin) @ basis
        mesh = make_mesh(vertices, data["faces"])
        closed_mesh = make_mesh(vertices, data["faces_closed"])
        for key, use_wall in (("wall_enabled", True), ("wall_disabled", False)):
            frames, command, corrections = run_rod(
                mesh, radii, -0.001 - length, samples[1], use_wall,
                advance_m=advance_m, steps=steps, release_guide=not args.fixed_guide,
                contact_length_iterations=args.contact_length_iterations,
            )
            report[key], labels, gaps = evaluate(
                frames, command, corrections, radii, samples[1], closed_mesh, origin, basis, data,
            )
            np.savez_compressed(args.out / f"{key}.npz", frames=frames, command=command,
                                corrections=corrections, radii=radii, basis=basis, origin=origin,
                                tip_labels=labels, clearance_mm=gaps)
    result = json.dumps(report, indent=2, allow_nan=False) + "\n"
    (args.out / "branch_trial.json").write_text(result)
    print(result, end="")


if __name__ == "__main__":
    main()
