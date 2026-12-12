"""Axial feed in the Case 8 right ICA. All positions and radii are in metres."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import warp as wp

from run_sensitivity import DT, STEP, ROOT, digest, make_mesh, ray_gap, project_interior
from run_i4h_taper import RodConfig, TaperedCatheterSolver, project_rod_lengths

DESIGN = Path(__file__).with_name("tenzig7_300mm_design.json")
BASIS = np.eye(3)[:, [2, 0, 1]]  # local +X = RAS superior, local Y/Z = R/A


def material(n, factor):
    """Preserve relative EI and GJ, anchored to the existing solver's strength scale."""
    d = json.loads(DESIGN.read_text())
    t, s = d["tip"], d["shaft"]
    if n != d["length_mm"] or s["id_mm"] or t["id_end_mm"] or s["variation"] != "linear":
        raise ValueError("Only the solid 300 mm team approximation is implemented")

    def radius(distance):
        return np.interp(distance, [0, t["length_mm"]], [t["od_end_mm"], s["od_mm"]]) / 2000

    nodes = radius(np.arange(n, -1, -1))
    depth = np.arange(n, 0, -1) - 0.5
    edges = radius(depth)
    knots = [0, s["start"]["from_tip_mm"], s["end"]["from_tip_mm"]]

    def modulus(key):
        return np.interp(depth, knots, [t[key], s["start"][key], s["end"][key]]) * 1e6

    # Physical descriptors for reporting. The upstream solver regularizes its
    # compliance denominator, so raw SI moments alone lose the tip contrast.
    inertia = np.pi * edges**4 / 4
    ei = modulus("E_mpa") * inertia
    gj = modulus("G_mpa") * 2 * inertia
    ref = np.pi * (s["od_mm"] / 2000)**4 / 4
    bends = 0.1 * factor * ei / (ref * t["E_mpa"] * 1e6)
    twists = 0.1 * gj / (2 * ref * t["G_mpa"] * 1e6)
    return nodes.astype("f"), edges, bends, twists, ei, gj


@wp.kernel
def feed(current: wp.array(dtype=wp.vec3), pos: wp.array(dtype=wp.vec3),
         inv: wp.array(dtype=float), mobile: wp.array(dtype=float), step: float):
    # Release by paid-out length. Re-testing a bent node's current position
    # would snap it back to the axis if it crossed the inlet again.
    i = wp.tid()
    x = current[0][0] + step * float(i)
    mobile[i] = inv[i]
    if x <= 0.0000001:
        pos[i] = wp.vec3(x, 0.0, 0.0)
        mobile[i] = 0.0


@wp.kernel
def limit_prediction(old: wp.array(dtype=wp.vec3), pos: wp.array(dtype=wp.vec3),
                     mobile: wp.array(dtype=float), bound: float,
                     attempts: wp.array(dtype=float)):
    # Numerical trust region BEFORE projection. No prescribed direction or
    # centerline inside the vessel. Log how much the limiter intervened.
    i = wp.tid()
    if mobile[i] <= 0.0:
        return
    delta = pos[i] - old[i]
    dist = wp.length(delta)
    if bound > 0.0 and dist > bound:
        attempts[i] = attempts[i] + 1.0
        pos[i] = old[i] + delta * (bound / dist)


@wp.kernel
def contact(old: wp.array(dtype=wp.vec3), pos: wp.array(dtype=wp.vec3),
            mobile: wp.array(dtype=float), r: wp.array(dtype=float),
            mesh: wp.uint64, mu: float, peaks: wp.array(dtype=float)):
    i = wp.tid()
    if mobile[i] == 0.0 or pos[i][0] <= 0.0:
        return
    q = wp.mesh_query_point_sign_normal(mesh, pos[i], 0.002)
    if not q.result:
        return
    offset = pos[i] - wp.mesh_eval_position(mesh, q.face, q.u, q.v)
    dist = wp.length(offset)
    depth = r[i] + q.sign * dist
    if depth <= 0.0 or dist < 1.0e-10:
        return
    inward = -q.sign * offset / dist
    delta = pos[i] - old[i]
    slide = delta - wp.dot(delta, inward) * inward
    # Position-level Coulomb approximation. No work is removed away from contact.
    loss = wp.min(1.0, mu * depth / wp.max(1.0e-12, wp.length(slide)))
    pos[i] = pos[i] + depth * inward - loss * slide
    peaks[i] = wp.max(peaks[i], depth)


class FeedSolver(TaperedCatheterSolver):
    def _project_track_guidance(self, ws, dev):
        wp.launch(feed, dim=ws.num_points, inputs=[ws.positions, ws.predicted_positions,
                  ws.inv_masses, self.mobile, STEP], device=dev)

    def _project_vessel_containment(self, ws, dev):
        self._project_track_guidance(ws, dev)
        wp.launch(limit_prediction, dim=ws.num_points, inputs=[ws.positions,
                  ws.predicted_positions, self.mobile, self.bound, self.attempts], device=dev)
        n = ws.num_points - 1
        for k in range(self.contact_length_iterations):
            for parity in (0, 1):
                wp.launch(project_rod_lengths, dim=(n+1)//2, inputs=[
                    ws.predicted_positions, self.mobile, STEP, parity, n], device=dev)
            if not self.collision_enabled:
                continue
            wp.launch(contact, dim=n+1, inputs=[ws.positions, ws.predicted_positions,
                      self.mobile, self.node_radii, self.collision_mesh.id,
                      self.mu, self.max_correction_by_node], device=dev)
            if (k+1) % 4 == 0 or k+1 == self.contact_length_iterations:
                for parity in (0, 1):
                    wp.launch(project_interior, dim=(n+1)//2, inputs=[
                        ws.predicted_positions, self.mobile, self.node_radii,
                        self.collision_mesh.id, parity, n], device=dev)


def simulate(mesh, n, bend, mu, walls, iterations, speed, advance, limit):
    cfg = RodConfig()
    cfg.geometry.num_segments = n
    cfg.geometry.segment_length = STEP
    cfg.geometry.rest_length = n * STEP
    radii, edges, bends, twists, ei, gj = material(n, bend)
    cfg.geometry.radius = edges.tolist()
    cfg.material.bend_stiffness_profile = bends.tolist()
    cfg.material.twist_stiffness_profile = twists.tolist()
    cfg.material.bend_stiffness = bend
    cfg.material.young_modulus = 1e6  # Scalar reference. EI variations are in the profiles.
    cfg.material.shear_modulus = 1e6 / 2.8
    cfg.material.damping = 0.10
    cfg.solver.gravity = (0.0, 0.0, 0.0)
    cfg.solver.newton_iterations = 8
    cfg.solver.num_substeps = 1
    cfg.solver.dt = DT
    base = -0.001 - n * STEP
    solver = FeedSolver(
        cfg, radii, release_guide=True, contact_length_iterations=iterations,
        collision_mesh=mesh, collision_enabled=walls,
        track_start=np.array([base - STEP, 0, 0], dtype=np.float32),
        track_dir=np.array([1, 0, 0], dtype=np.float32),
        track_length=STEP - base, tip_num_edges=14, particle_radius=float(radii[0]),
        segment_length=STEP, floor_z=None, initial_height=0.0,
        collision_iterations=3, max_dist=0.005,
    )
    solver.bound = float(limit / 1000)
    solver.attempts = wp.zeros(n+1, dtype=float, device=cfg.device)
    solver.mu = float(mu)
    solver.mobile = wp.zeros(n+1, dtype=float, device=cfg.device)
    ws = solver._ws
    np.testing.assert_allclose(ws.bend_stiffness.numpy()[:, 0], bends, rtol=1e-5)
    initial = ws.positions.numpy()
    initial[:, 0] += base
    for dest in (ws.positions, ws.predicted_positions):
        dest.assign(wp.array(initial, dtype=wp.vec3, device=cfg.device))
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
        wp.copy(frames, ws.positions, dest_offset=index*(n+1), count=n+1)
    frames = frames.numpy().reshape(steps+1,n+1,3)
    np.testing.assert_allclose(frames[:, 0, 0], base + command, atol=2e-7)
    return frames, command, solver.max_correction_by_node.numpy(), radii, ei, gj, int(solver.attempts.numpy().sum())



def audit(frames, cmd, radii, closed):
    """Audit every frame and eight samples per edge on the closed mesh by resampling the saved state."""
    n = len(radii) - 1
    paid = cmd[:, None] + STEP * (np.arange(n+1) - n - 1)
    if not np.isfinite(frames).all():
        raise FloatingPointError("Nonfinite rod state")
    drift = np.linalg.norm(frames - paid[:, :, None]*np.array([1, 0, 0]), axis=2)
    drift = np.where(paid < -1e-7, drift, 0).max(axis=1) * 1000
    error = np.abs(np.linalg.norm(np.diff(frames, axis=1), axis=2)-STEP).max(axis=1)*1000
    gap = np.full(len(cmd), np.inf)
    for u in np.arange(1, 9)/8:
        pts = (1-u)*frames[:, :-1] + u*frames[:, 1:]
        radius = (1-u)*radii[:-1] + u*radii[1:]
        i, j = np.where(pts[:, :, 0] >= 0)
        if not len(i):
            continue
        g = wp.empty(len(i), dtype=float, device="cuda")
        wp.launch(ray_gap, dim=len(i), inputs=[closed.id,
                  wp.array(pts[i, j], dtype=wp.vec3, device="cuda"),
                  wp.array(radius[j], dtype=float, device="cuda"), g], device="cuda")
        np.minimum.at(gap, i, g.numpy()*1000)
    # Report first failure. A later recovery cannot restore a valid trajectory.
    escaped = np.any((paid > 0.001) & (frames[:, :, 0] < -1e-6), axis=1)
    valid = ~np.logical_or.accumulate((gap < -0.05) | (error > 0.1) | (drift > 0.001) | escaped)
    gap[~np.isfinite(gap)] = np.nan
    return drift, error, gap, valid


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mesh", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--iterations", type=int, default=16)
    p.add_argument("--speed", type=float, default=10, help="mm/s")
    p.add_argument("--advance", type=float, default=30, help="mm")
    p.add_argument("--limit", type=float, default=0.1, help="prediction bound per step, mm (0 disables)")
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()
    if not (0 <= args.limit <= 2 and 0 < args.speed <= 20 and 2 <= args.advance <= 45 and args.iterations > 0):
        p.error("Use 2-45 mm, positive speed up to 20 mm/s and positive iterations.")
    with np.load(args.mesh) as a:
        origin = a["origin"]
        v = (a["vertices_m"] - origin) @ BASIS
        mesh = make_mesh(v, a["faces_closed"])  # cap is below the feed plane
        closed = mesh
        meta = dict(stride=int(a["stride"]), spacing_mm=a["spacing_mm"].tolist(),
                    source_sha256=str(a["source_hash"]), triangles=len(a["faces"]))
    folder = args.out
    folder.mkdir(parents=True, exist_ok=False)
    solver = ROOT / "catheter-vasculature-solver/src/catheter_vasculature_solver"
    meta.update(pose_origin_m=origin.tolist(), basis=BASIS.tolist(), dt_s=DT,
                mesh_sha256=digest(args.mesh), design_sha256=digest(DESIGN),
                solver_sha256={f.name: digest(f) for f in sorted(solver.glob("*.py"))},
                script_sha256=digest(Path(__file__)), warp=wp.__version__,
                arguments={k: str(v) for k, v in vars(args).items()})
    (folder/"manifest.json").write_text(json.dumps(meta, indent=2))
    mu0 = float(json.loads(DESIGN.read_text())["friction"])
    cases = [("reference", 1., mu0, True)]
    if not args.pilot:
        cases += [(f"b{int(b*100):03d}_mu{int(m*100):02d}", b, m, True)
                  for b in (0.5, 1., 2.) for m in (0., mu0, 2*mu0) if (b, m) != (1., mu0)]
        cases += [("repeat", 1., mu0, True), ("no_wall", 1., 0., False)]
    with (folder/"summary.csv").open("w", newline="") as f:
        for name, bend, mu, walls in cases:
            print("Starting", folder, name, flush=True)
            frames, cmd, corrections, radii, ei, gj, limited = simulate(
                mesh, 300, bend, mu, walls, args.iterations, args.speed, args.advance, args.limit)
            drift, error, gap, valid = audit(frames, cmd, radii, closed)
            tip = (frames[:, -1] @ BASIS.T + origin)*1000
            if name == "reference":
                reference = tip.copy()
            mm = cmd*1000
            depth = frames[:, -1, 0]*1000
            tail = np.searchsorted(mm, mm[-1]-5)
            step = np.linalg.norm(np.diff(frames, axis=0), axis=2).max()*1000
            row = dict(stride=meta["stride"], run=name, bend=bend, mu=mu, walls=int(walls),
                       limited=limited, max_step_mm=step, depth_mm=depth[-1], last5_gain_mm=depth[-1]-depth[tail],
                       min_gap_mm=np.nanmin(gap), max_error_mm=error.max(),
                       feed_drift_mm=drift.max(), max_correction_mm=corrections.max()*1000,
                       valid_to_mm=mm[valid].max() if valid.any() else -1,
                       geometry_pass=int(valid[-1]), max_tip_delta_mm=np.linalg.norm(tip-reference, axis=1).max(),
                       R_mm=tip[-1, 0], A_mm=tip[-1, 1], S_mm=tip[-1, 2])
            np.savez_compressed(folder/(name+".npz"), frames=frames, command_mm=mm,
                                tip_ras_mm=tip, radii_m=radii, ei_Nm2=ei*bend, gj_Nm2=gj,
                                feed_drift_mm=drift, segment_error_mm=error,
                                wall_gap_mm=gap, valid=valid)
            if name == "reference":
                writer = csv.DictWriter(f, fieldnames=row)
                writer.writeheader()
            writer.writerow({k: round(float(v), 7) if isinstance(v, (float, np.floating))
                             else v for k, v in row.items()})
            f.flush()
            print(name, "depth, gap, error, valid through", *(round(float(row[k]), 5)
                  for k in ("depth_mm", "min_gap_mm", "max_error_mm", "valid_to_mm")), flush=True)


if __name__ == "__main__":
    main()
