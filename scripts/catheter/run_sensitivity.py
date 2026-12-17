"""Headless Case 008 sensitivity test. Run with the team's variable-radius i4h package."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import warp as wp

from audit_topcow8_branch import ROOT, NAMES
from run_i4h_branch import evaluate, make_mesh, measure_clearance
from run_i4h_taper import (RodConfig, TaperedCatheterSolver, world_basis,
                           project_rod_lengths, project_tapered_wall)

DT = 1 / 240
STEP = 0.001
BAND = 0.00005  # 0.05 mm shell at the tapered surface


@wp.kernel
def damp_contact(pos: wp.array(dtype=wp.vec3), vel: wp.array(dtype=wp.vec3),
                 inv_mass: wp.array(dtype=float), radii: wp.array(dtype=float),
                 mesh: wp.uint64, coeff: float, band: float,
                 removed: wp.array(dtype=float)):
    """Damp sliding only near a wall. This is a velocity proxy, not Coulomb friction."""
    i = wp.tid()
    if inv_mass[i] <= 0.0 or pos[i][0] <= 0.0:
        return
    hit = wp.mesh_query_point_sign_normal(mesh, pos[i], 0.005)
    if not hit.result:
        return
    p = wp.mesh_eval_position(mesh, hit.face, hit.u, hit.v)
    delta = pos[i] - p
    dist = wp.length(delta)
    if dist < 1.0e-9:
        return
    gap = -hit.sign * dist - radii[i]
    weight = 1.0 - wp.clamp(gap / band, 0.0, 1.0)
    normal = delta / dist
    slide = vel[i] - wp.dot(vel[i], normal) * normal
    dv = coeff * weight * slide
    vel[i] = vel[i] - dv
    removed[i] = wp.max(removed[i], wp.length(dv))


def profile(n, bend, twist):
    """Match _build_tenzing7_profiles at a18a86a. Also sample radii at nodes."""
    def blend(x):
        u = np.clip((x - n * STEP + 0.020) / 0.020, 0, 1)
        return u * u * (3 - 2 * u)

    edge = blend((np.arange(n) + 0.5) * STEP)
    node = blend(np.arange(n + 1) * STEP)
    def radius(b):
        return (0.0007874 - b * 0.0003937).astype(np.float32)
    return radius(node), radius(edge), bend * (1 - 0.75 * edge), twist * (1 - 0.50 * edge)


@wp.kernel
def project_interior(pos: wp.array(dtype=wp.vec3), inv: wp.array(dtype=float),
                     radius: wp.array(dtype=float), mesh: wp.uint64, parity: int, n: int):
    """Adjacent edges share a node. Update even and odd edges in separate launches."""
    i = 2 * wp.tid() + parity
    if i >= n or wp.max(pos[i][0], pos[i+1][0]) <= 0.0:
        return
    a = pos[i]
    b = pos[i+1]
    for k in range(1, 4):
        u = float(k) * 0.25
        v = 1.0 - u
        p = v * a + u * b
        if p[0] <= 0.0:
            continue
        hit = wp.mesh_query_point_sign_normal(mesh, p, 0.005)
        if not hit.result:
            continue
        near = wp.mesh_eval_position(mesh, hit.face, hit.u, hit.v)
        delta = p - near
        d = wp.length(delta)
        r = v * radius[i] + u * radius[i+1]
        # This runs after node containment. For an interior sample use its
        # nearest-wall distance, avoiding discontinuous signs on faceted ridges.
        # Independent signed validation still rejects any exterior trajectory.
        if d >= r or d < 1.0e-9:
            continue
        weight = v*v*inv[i] + u*u*inv[i+1]
        if weight > 0.0:
            shift = delta * ((r - d) / (d * weight))
            a = a + v * inv[i] * shift
            b = b + u * inv[i+1] * shift
    pos[i] = a
    pos[i+1] = b


class EdgeContactSolver(TaperedCatheterSolver):
    """Alternate length, node and interior projections, keeping the upstream solver intact."""
    def _project_length_and_contact(self, ws, dev):
        n = ws.num_points - 1
        for sweep in range(self.contact_length_iterations):
            self._project_track_guidance(ws, dev)
            for parity in (0, 1):
                wp.launch(project_rod_lengths, dim=(n+1)//2, inputs=[
                    ws.predicted_positions, ws.inv_masses, self.guide_step_size, parity, n], device=dev)
            wp.launch(project_tapered_wall, dim=ws.num_points, inputs=[
                ws.positions, ws.predicted_positions, ws.inv_masses, self.node_radii,
                self.max_correction_by_node, self.collision_mesh.id, self.max_dist], device=dev)
            # Avoid extra queries on every sweep, but always finish with edge contact.
            if (sweep+1) % 4 == 0 or sweep+1 == self.contact_length_iterations:
                for parity in (0, 1):
                    wp.launch(project_interior, dim=(n+1)//2, inputs=[
                        ws.predicted_positions, ws.inv_masses, self.node_radii,
                        self.collision_mesh.id, parity, n], device=dev)


def simulate(mesh, n, bend, drag, walls, iterations, speed, advance, node_only):
    cfg = RodConfig()
    cfg.geometry.num_segments = n
    cfg.geometry.segment_length = STEP
    cfg.geometry.rest_length = n * STEP
    radii, edges, bends, twists = profile(n, bend, cfg.material.twist_stiffness)
    cfg.geometry.radius = edges.tolist()
    cfg.material.bend_stiffness_profile = bends.tolist()
    cfg.material.twist_stiffness_profile = twists.tolist()
    cfg.material.bend_stiffness = bend
    cfg.material.young_modulus = 1e6  # Team viewport default, not a measured material
    cfg.material.shear_modulus = 1e6 / 2.6
    cfg.material.damping = 0.10
    cfg.solver.gravity = (0.0, 0.0, 0.0)
    cfg.solver.newton_iterations = 8
    cfg.solver.num_substeps = 1
    cfg.solver.dt = DT
    base = -0.001 - n * STEP
    solver_type = TaperedCatheterSolver if node_only else EdgeContactSolver
    solver = solver_type(
        cfg, radii, release_guide=True, contact_length_iterations=iterations,
        collision_mesh=mesh, collision_enabled=walls,
        track_start=np.array([base - STEP, 0, 0], dtype=np.float32),
        track_dir=np.array([1, 0, 0], dtype=np.float32),
        track_length=STEP - base, tip_num_edges=14, particle_radius=float(radii[0]),
        segment_length=STEP, floor_z=None, initial_height=0.0,
        collision_iterations=3, max_dist=0.005,
    )
    ws = solver._ws
    np.testing.assert_allclose(ws.bend_stiffness.numpy()[:, 0], bends, rtol=1e-5)
    initial = ws.positions.numpy()
    initial[:, 0] += base
    for dest in (ws.positions, ws.predicted_positions):
        dest.assign(wp.array(initial, dtype=wp.vec3, device=cfg.device))
    peak = wp.zeros(n + 1, dtype=float, device=cfg.device)
    # Warm up the CUDA graph with no insertion. Its first capture takes an extra step.
    solver.step(DT)
    steps = round(advance / speed / DT)
    command = np.linspace(0, advance / 1000, steps + 1)
    # Keep frames on device until completion to avoid a CPU sync for each step.
    frames = wp.empty((steps+1)*(n+1), dtype=wp.vec3, device=cfg.device)
    wp.copy(frames, ws.positions, count=n+1)
    for index, x in enumerate(command[1:], 1):
        solver.set_root_position([base + x, 0, 0])
        solver.step(DT)
        # Integration recreates velocities from position changes. Apply the
        # tangential loss afterwards so it survives into the next prediction.
        if walls and drag:
            wp.launch(damp_contact, dim=n + 1, inputs=[
                ws.positions, ws.velocities, ws.inv_masses, solver.node_radii,
                mesh.id, drag, BAND, peak], device=cfg.device)
        wp.copy(frames, ws.positions, dest_offset=index*(n+1), count=n+1)
    frames = frames.numpy().reshape(steps+1,n+1,3)
    np.testing.assert_allclose(frames[:, 0, 0], base + command, atol=2e-7)
    return frames, command, solver.max_correction_by_node.numpy(), radii, float(peak.numpy().max())



@wp.kernel
def ray_gap(mesh: wp.uint64, pts: wp.array(dtype=wp.vec3), r: wp.array(dtype=float), out: wp.array(dtype=float)):
    i = wp.tid()
    q = wp.mesh_query_point(mesh, pts[i], 0.2)
    out[i] = -1.0
    if q.result:
        near = wp.mesh_eval_position(mesh, q.face, q.u, q.v)
        out[i] = -q.sign * wp.length(pts[i] - near) - r[i]

def intermediate_gaps(frames, radii, closed, origin, basis, data):
    """Sample between rod nodes as an independent, stricter contact check."""
    lowest = np.full(len(frames), np.inf)
    normal_low = lowest.copy()
    for u in np.arange(1, 8) / 8:
        p = frames[:, :-1] * (1-u) + frames[:, 1:] * u
        r = radii[:-1] * (1-u) + radii[1:] * u
        mask = (p @ basis[2] + origin[2]) >= data["vertices_m"][:, 2].min() + STEP
        i, j = np.where(mask)
        if not len(i):
            continue
        gaps = wp.empty(len(i), dtype=float, device="cuda")
        inputs = [closed.id, wp.array(p[i, j], dtype=wp.vec3, device="cuda"),
                  wp.array(r[j], dtype=float, device="cuda"), gaps]
        # The evaluation surface is closed. Use ray parity for the sign and
        # preserve the face-normal diagnostic separately at sharp ridges.
        for kernel, arr in ((ray_gap, lowest), (measure_clearance, normal_low)):
            wp.launch(kernel, dim=len(i), device="cuda", inputs=inputs)
            np.minimum.at(arr, i, gaps.numpy() * 1000)
    return lowest, normal_low


def window(mask, mm):
    """Start of the first five-frame window, or blank if no qualifying entry."""
    if len(mm) >= 5:
        starts = np.flatnonzero(np.convolve(mask.astype(int), np.ones(5), "valid") == 5)
        if len(starts):
            return round(float(mm[starts[0]]), 5)
    return None


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--length-mm", type=int, choices=[100, 300], default=100)
    parser.add_argument("--iterations", type=int, default=64)
    parser.add_argument("--speed", type=float, default=5.0)
    parser.add_argument("--advance", type=float, default=30.0)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--node-only", action="store_true", help="Ablate edge contact while retaining the full audit")
    args = parser.parse_args()
    if not (0 < args.speed <= 20 and 1 <= args.advance <= 40 and args.iterations > 0):
        parser.error("Invalid speed, advance or iteration count")
    args.out.mkdir(parents=True, exist_ok=False)
    geo = ROOT / "diagnostics/mahmoud_contact_geometry.json"
    geometry = json.loads(geo.read_text())
    basis = world_basis(np.asarray(geometry["direction"]))
    origin = np.asarray(geometry["tip_position_m"]) + STEP * basis[:, 0]
    with np.load(args.mesh) as archive:
        data = dict(archive)
    verts = (data["vertices_m"] - origin) @ basis
    mesh = make_mesh(verts, data["faces"])
    closed = make_mesh(verts, data["faces_closed"])
    source = ROOT / "catheter-vasculature-solver/src/catheter_vasculature_solver"
    meta = dict(solver_reference="a18a86a29291aa8d19cf4e6feecf2458439e0008",
                solver_sha256={p.name: digest(p) for p in sorted(source.glob("*.py"))},
                script_sha256=digest(Path(__file__)), mesh_sha256=digest(args.mesh),
                geometry_sha256=digest(geo), warp=wp.__version__, dt_s=DT, band_m=BAND,
                young_pa=1e6, segment_mm=1, pose_origin_m=origin.tolist(), basis=basis.tolist(),
                arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()})
    (args.out / "manifest.json").write_text(json.dumps(meta, indent=2))
    cases = [("reference", 0.1, 0.05, True)]
    if not args.pilot:
        cases += [(f"b{int(b*100):02d}_d{int(d*100):02d}", b, d, True)
                  for b in (0.05, 0.1, 0.2) for d in (0, 0.05, 0.1)
                  if (b, d) != (0.1, 0.05)]
        cases += [("repeat", 0.1, 0.05, True), ("no_wall", 0.1, 0, False)]
    rows = []
    for name, bend, drag, walls in cases:
        print("START", name, flush=True)
        frames, cmd, corrections, radii, dv = simulate(
            mesh, args.length_mm, bend, drag, walls, args.iterations, args.speed, args.advance, args.node_only)
        report, labels, gaps = evaluate(frames, cmd, corrections, radii, STEP, closed, origin, basis, data)
        inter, normal_low = intermediate_gaps(frames, radii, closed, origin, basis, data)
        finite = np.isfinite(inter)
        mm = cmd * 1000
        error = np.abs(np.linalg.norm(np.diff(frames, axis=1), axis=2) - STEP).max(axis=1) * 1000
        bad = np.any(gaps < -0.05, axis=1) | (error > 0.1) | (inter < -0.05)
        valid = ~np.logical_or.accumulate(bad)
        tip = (frames[:, -1] @ basis.T + origin) * 1000
        if name == "reference":
            reference = tip.copy()
        delta = np.linalg.norm(tip - reference, axis=1)
        row = dict(run=name, bend=bend, drag=drag, walls=walls,
                   length_mm=args.length_mm, advance_mm=args.advance, steps=len(cmd)-1,
                   peak_damping_mm_s=1000 * dv, tip_axial_mm=report["final_tip_axial_from_inlet_mm"],
                   tip_r_mm=tip[-1, 0], tip_a_mm=tip[-1, 1], tip_s_mm=tip[-1, 2],
                   max_tip_delta_mm=delta.max(), final_tip_delta_mm=delta[-1],
                   max_length_error_mm=error.max(), min_node_gap_mm=report["min_evaluated_node_clearance_mm"],
                   min_inter_gap_mm=inter[finite].min() if finite.any() else None,
                   first_invalid_mm=mm[bad][0] if bad.any() else None,
                   normal_inter_flags=int((normal_low < -0.05).sum()),
                   invalid_frames=int(bad.sum()), final_label=report["final_tip_voxel_label"])
        for label, vessel in enumerate(NAMES[1:], 2):
            row[vessel+"_node_mm"] = report["branches"][vessel]["first_five_valid_samples_start_mm"]
            inside = (labels == label) & np.isfinite(gaps[:, -1])
            row[vessel+"_strict_mm"] = window(inside & valid, mm) if walls else None
        rows.append(row)
        np.savez_compressed(args.out / (name+".npz"), frames=frames, command_mm=mm,
                            tip_ras_mm=tip, labels=labels, valid=valid, radii_m=radii,
                            node_gap_mm=gaps, inter_gap_mm=inter, inter_normal_mm=normal_low, length_error_mm=error)
        with (args.out / "summary.csv").open("w", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(rows)
        print("DONE", name, "label", row["final_label"], "invalid", row["invalid_frames"],
              "L", row["L_PCA_strict_mm"], "delta", round(delta.max(), 5), flush=True)


if __name__ == "__main__":
    main()
