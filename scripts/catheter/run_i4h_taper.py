"""One-axis TopCoW basilar inlet demo using the pinned i4h XCathRodSolver."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    app = None
    if args.render:
        from isaacsim import SimulationApp
        app = SimulationApp({"headless": False, "width": 1600, "height": 900})

import warp as wp
from pxr import Gf, Usd, UsdGeom
from catheter_vasculature_solver import RodConfig, XCathRodSolver

# This demonstration runs forward dynamics only.
wp.config.enable_backward = False
for module_name in ("xpbd_rod_solver", "xcath_rod_solver"):
    wp.set_module_options({"enable_backward": False, "optimization_level": 1},
                          module=sys.modules[f"catheter_vasculature_solver.{module_name}"])
wp.set_module_options({"enable_backward": False})


@wp.kernel
def project_tapered_wall(
    current: wp.array(dtype=wp.vec3),
    predicted: wp.array(dtype=wp.vec3),
    inv_mass: wp.array(dtype=float),
    radius: wp.array(dtype=float),
    correction: wp.array(dtype=float),
    mesh: wp.uint64,
    query_distance: float,
):
    i = wp.tid()
    p = predicted[i]
    # Local x=0 is the inlet plane. Outside the inlet the rod is free.
    if inv_mass[i] <= 0.0 or p[0] <= 0.0:
        return
    hit = wp.mesh_query_point_sign_normal(mesh, p, query_distance)
    if not hit.result:
        return
    nearest = wp.mesh_eval_position(mesh, hit.face, hit.u, hit.v)
    delta = p - nearest
    distance = wp.length(delta)
    depth = hit.sign * distance + radius[i]
    if depth <= 0.0 or distance <= 1.0e-9:
        return
    normal = delta * (hit.sign / distance)
    projected = p - normal * depth
    projected = projected - normal * wp.max(wp.dot(projected - current[i], normal), 0.0)
    correction[i] = wp.max(correction[i], wp.length(projected - p))
    predicted[i] = projected


@wp.kernel
def project_releasing_guide(
    current: wp.array(dtype=wp.vec3), predicted: wp.array(dtype=wp.vec3),
    inv_mass: wp.array(dtype=float), step_size: float, first_x: float,
    stiffness: float, fixed_end: int,
):
    index = wp.tid()
    nominal_x = current[0][0] + float(index) * step_size
    if index >= fixed_end or nominal_x > 0.0 or inv_mass[index] <= 0.0:
        return
    point = predicted[index]
    guide_point = wp.vec3(wp.clamp(point[0], first_x, 0.0), 0.0, 0.0)
    predicted[index] = point + (guide_point - point) * stiffness


@wp.kernel
def project_rod_lengths(
    predicted: wp.array(dtype=wp.vec3), inv_mass: wp.array(dtype=float),
    rest_length: float, parity: int, edge_count: int,
):
    # Edges of the same parity share no vertices.
    left = 2 * wp.tid() + parity
    if left >= edge_count:
        return
    right = left + 1
    w_left = inv_mass[left]
    w_right = inv_mass[right]
    total_weight = w_left + w_right
    delta = predicted[right] - predicted[left]
    distance = wp.length(delta)
    if total_weight <= 0.0 or distance <= 1.0e-10:
        return
    # Split the correction by inverse mass so a pinned endpoint stays fixed.
    correction = delta * ((distance - rest_length) / (distance * total_weight))
    predicted[left] = predicted[left] + w_left * correction
    predicted[right] = predicted[right] - w_right * correction


class TaperedCatheterSolver(XCathRodSolver):
    """Reuse i4h rod dynamics and track guidance with tapered SDF clearance."""

    def __init__(self, config, radii, *, release_guide, contact_length_iterations, **kwargs):
        self.contact_length_iterations = contact_length_iterations
        self.release_guide = release_guide
        self.guide_step_size = config.geometry.segment_length
        super().__init__(config, **kwargs)
        self.node_radii = wp.array(radii, dtype=float, device=config.device)
        self.max_correction_by_node = wp.zeros(self.num_points, dtype=float, device=config.device)

    def _project_track_guidance(self, ws, dev):
        if not self.release_guide:
            super()._project_track_guidance(ws, dev)
            return
        # CUDA graphs read the current root on each replay.
        wp.launch(project_releasing_guide, dim=ws.num_points, inputs=[
            ws.positions, ws.predicted_positions, ws.inv_masses, self.guide_step_size,
            float(self.track_start[0]), float(self.track_stiffness),
            ws.num_points - self.tip_num_edges,
        ], device=dev)

    def _project_length_and_contact(self, ws, dev):
        edge_count = ws.num_points - 1
        wall_args = [ws.positions, ws.predicted_positions, ws.inv_masses,
                     self.node_radii, self.max_correction_by_node,
                     self.collision_mesh.id, self.max_dist]
        # A wall-only correction can stretch nearby segments. Each sweep
        # restores segment lengths and ends by enforcing wall clearance.
        for _ in range(self.contact_length_iterations):
            self._project_track_guidance(ws, dev)
            for parity in (0, 1):
                wp.launch(project_rod_lengths, dim=(edge_count + 1) // 2, inputs=[
                    ws.predicted_positions, ws.inv_masses, self.guide_step_size,
                    parity, edge_count,
                ], device=dev)
            wp.launch(project_tapered_wall, dim=ws.num_points, inputs=wall_args, device=dev)

    def _project_vessel_containment(self, ws, dev):
        if not self.collision_enabled:
            return
        if self.contact_length_iterations:
            self._project_length_and_contact(ws, dev)
            return
        for _ in range(self.collision_iterations):
            wp.launch(project_tapered_wall, dim=ws.num_points, inputs=[
                ws.positions, ws.predicted_positions, ws.inv_masses, self.node_radii,
                self.max_correction_by_node, self.collision_mesh.id, self.max_dist,
            ], device=dev)


def world_basis(direction):
    x_axis = direction / np.linalg.norm(direction)
    y_axis = np.cross([0, 1, 0], x_axis)
    y_axis /= np.linalg.norm(y_axis)
    return np.stack([x_axis, y_axis, np.cross(x_axis, y_axis)], axis=1)


def mesh_for_solver(stage, path, origin, basis):
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath(path))
    if not mesh or set(mesh.GetFaceVertexCountsAttr().Get()) != {3}:
        raise ValueError(f"Expected a triangulated basilar artery at {path}")
    transform = UsdGeom.XformCache().GetLocalToWorldTransform(mesh.GetPrim())
    verts = np.array([transform.Transform(Gf.Vec3d(*p)) for p in mesh.GetPointsAttr().Get()])
    faces = np.array(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int32).reshape(-1, 3)
    # The contact scene has inward winding; Warp's signed query expects outward.
    faces = np.ascontiguousarray(faces[:, ::-1])
    verts = np.ascontiguousarray((verts - origin) @ basis, dtype=np.float32)
    return wp.Mesh(points=wp.array(verts, dtype=wp.vec3, device="cuda"),
                   indices=wp.array(faces.ravel(), dtype=wp.int32, device="cuda"))


def run_rod(mesh, radii, local_base, step_size, use_walls, *,
            advance_m=0.010, steps=480, release_guide=False, contact_length_iterations=0):
    cfg = RodConfig()
    cfg.geometry.num_segments = len(radii) - 1
    cfg.geometry.segment_length = step_size
    cfg.geometry.rest_length = step_size * cfg.geometry.num_segments
    cfg.geometry.radius = float(radii[0])
    cfg.solver.gravity = (0.0, 0.0, 0.0)
    cfg.solver.newton_iterations = 8
    cfg.material.damping = 0.10
    dt = 1.0 / 240.0
    cfg.solver.dt = dt
    track = np.array([local_base - step_size, 0, 0], dtype=np.float32)
    solver = TaperedCatheterSolver(
        cfg, radii, release_guide=release_guide,
        contact_length_iterations=contact_length_iterations,
        collision_mesh=mesh, collision_enabled=use_walls,
        track_start=track, track_dir=np.array([1, 0, 0], dtype=np.float32),
        track_length=-float(track[0]), tip_num_edges=14,
        particle_radius=float(radii[0]), segment_length=step_size,
        floor_z=None, initial_height=0.0, collision_iterations=3,
        max_dist=0.005,
    )
    # Upstream starts along +X at the origin. Translate that state onto the track.
    workspace = solver._ws
    initial = workspace.positions.numpy()
    initial[:, 0] += local_base
    for dest in (workspace.positions, workspace.predicted_positions):
        dest.assign(wp.array(initial, dtype=wp.vec3, device=cfg.device))
    print(f"Stepping rod with vessel contact = {use_walls}", flush=True)
    frames = [initial.copy()]
    command = np.linspace(0, advance_m, steps + 1)
    for advance in command[1:]:
        solver.set_root_position([local_base + advance, 0, 0])
        solver.step(dt)
        frames.append(solver.positions.detach().cpu().numpy().copy())
    return np.asarray(frames), command, solver.max_correction_by_node.numpy()


def simulate(root, out):
    geometry = json.loads((root / "diagnostics/mahmoud_contact_geometry.json").read_text())
    parameters = geometry["config"]
    basis = world_basis(np.asarray(geometry["direction"]))
    origin = np.asarray(geometry["tip_position_m"]) + 0.001 * basis[:, 0]
    stage = Usd.Stage.Open(str(root / geometry["scene"]))
    mesh = mesh_for_solver(stage, geometry["inlet"]["mesh_path"], origin, basis)
    length = parameters["length_m"]
    samples = np.linspace(0.0, length, 101)
    tip_weight = np.clip((samples - length + parameters["taper_length_m"]) /
                         parameters["taper_length_m"], 0, 1)
    radii = np.asarray((1 - tip_weight) * parameters["shaft_radius_m"] +
                       tip_weight * parameters["tip_radius_m"], dtype=np.float32)
    base = -0.001 - length
    frames, command, corrections = run_rod(mesh, radii, base, samples[1], True)
    control, _, control_corrections = run_rod(mesh, radii, base, samples[1], False)
    lengths = np.linalg.norm(np.diff(frames, axis=1), axis=2)
    report = {
        "upstream_commit": "6232f84e5c6878f5df3012b97172d6a64015ae5f",
        "solver": "XCathRodSolver, adapted SDF containment with per-node clearance",
        "steps": len(command) - 1,
        "root_advance_mm": float(command[-1] * 1000),
        "rod_elements": len(radii) - 1,
        "shaft_diameter_mm": float(2000 * radii[0]),
        "tip_diameter_mm": float(2000 * radii[-1]),
        "taper_length_mm": parameters["taper_length_m"] * 1000,
        "initial_tip_axial_mm": float(frames[0, -1, 0] * 1000),
        "final_tip_axial_from_inlet_mm": float(frames[-1, -1, 0] * 1000),
        "max_segment_length_error_mm": float(np.max(np.abs(lengths - samples[1])) * 1000),
        "max_wall_projection_mm": float(corrections.max() * 1000),
        "nodes_corrected_by_wall": int(np.count_nonzero(corrections)),
        "no_wall_max_projection_mm": float(control_corrections.max() * 1000),
        "tip_difference_vs_no_wall_mm": float(np.linalg.norm(frames[-1, -1] - control[-1, -1]) * 1000),
        "checks": {
            "finite": bool(np.isfinite(frames).all() and np.isfinite(control).all()),
            "starts_outside": bool(frames[0, -1, 0] < 0),
            "ends_beyond_inlet": bool(frames[-1, -1, 0] > 0.002),
            "root_tracks_command": bool(np.max(np.abs(frames[:, 0, 0] - base - command)) < 1e-6),
            "lengths_bounded": bool(np.max(np.abs(lengths - samples[1])) < 0.0005),
            "taper_decreases": bool(np.all(np.diff(radii) <= 0) and radii[0] > radii[-1]),
        },
    }
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "trajectory.npz", xyz=frames @ basis.T + origin,
                        control_xyz=control @ basis.T + origin, radii=radii,
                        command=command, origin=origin, basis=basis)
    (out / "run_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    if not all(report["checks"].values()):
        raise RuntimeError("Insertion diagnostic failed")


def main():
    root = Path(__file__).resolve().parents[2]
    if args.render:
        from render_i4h_taper import render
        render(app, root, args.out)
    else:
        simulate(root, args.out)


if __name__ == "__main__":
    try:
        main()
    finally:
        if app is not None:
            app.close()
