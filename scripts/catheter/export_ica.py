"""Render three measured ICA runs at equal scale. Use the existing Isaac capture script."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdLux

from export_sweep_replay import surface, pose, tube


def panel(stage, folder, mesh, run, label, color, shift):
    meta = json.loads((folder/"manifest.json").read_text())
    if hashlib.sha256(mesh.read_bytes()).hexdigest() != meta["mesh_sha256"]:
        raise ValueError("Mismatched surface")
    with np.load(mesh) as a, np.load(folder/(run + ".npz")) as d:
        origin = a["origin"]
        wall = a["vertices_m"] - origin
        faces = a["faces"]
        # Display only the inlet and first bend. Dynamics use the complete volume.
        faces = faces[wall[faces, 2].max(axis=1) <= 0.031]
        # A descending branch can reappear below the display cut. Keep only
        # triangles connected to the inlet in this view, without editing the mask.
        active = np.zeros(len(wall), dtype=bool)
        active[faces[wall[faces, 2].min(axis=1) < 1e-7]] = True
        while True:
            group = active[faces].any(axis=1)
            count = active.sum()
            active[faces[group]] = True
            if active.sum() == count:
                break
        faces = faces[group]
        used, index = np.unique(faces.ravel(), return_inverse=True)
        vessel = surface(stage, label+"_ICA", index.reshape(-1, 3), (0.13, 0.51, 0.74), 0.15)
        offset = np.array([shift, 0, 0.1])  # clear the viewport grid
        pose(vessel, wall[used]+offset)
        # Crop only the shaft outside the field of view, keeping every tip position.
        xyz = d["frames"][:, -48:] @ np.array(meta["basis"]).T
        np.testing.assert_allclose((xyz[:, -1]+origin)*1000, d["tip_ras_mm"], atol=1e-5)
        if not d["valid"].all():
            raise ValueError(f"{run} fails the geometric screen")
        xyz += offset
        r = d["radii_m"][-48:]
        _, quads = tube(xyz[0], r)
        rod = surface(stage, label+"_Rod", quads, color, 1.0)
        pose(rod, tube(xyz[-1], r)[0])
        times = sorted(set(range(0, len(xyz), 8)) | {len(xyz)-1})
        for i in times:
            pose(rod, tube(xyz[i], r)[0], i * meta["dt_s"] * 30)
        return label, xyz, times, meta["dt_s"], d["command_mm"], origin


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path, help="Parent of ica-input, ica-native and ica-coarse")
    args = parser.parse_args()
    base = args.base
    out = base/"ica-comparison.usdc"
    stage = Usd.Stage.CreateNew(str(out.resolve()))
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    stage.SetFramesPerSecond(30)
    stage.SetTimeCodesPerSecond(30)
    stage.SetStartTimeCode(0)
    panels = [
        panel(stage, base/"ica-native", base/"ica-input/ica1.npz", "b100_mu00",
              "NativeNoFriction", (1., 0.53, 0.05), -0.023),
        panel(stage, base/"ica-native", base/"ica-input/ica1.npz", "reference",
              "NativeBaseline", (1., 0.23, 0.055), 0.),
        panel(stage, base/"ica-coarse", base/"ica-input/ica2.npz", "reference",
              "CoarseBaseline", (0.15, 0.94, 0.55), 0.023)]
    stage.SetEndTimeCode(panels[0][2][-1]*panels[0][3]*30)
    UsdLux.DomeLight.Define(stage, "/World/Light").CreateIntensityAttr(800.0)
    camera = UsdGeom.Camera.Define(stage, "/World/Case8Camera")
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.0001, 2.0))
    camera.CreateFocalLengthAttr(26.0)
    target = Gf.Vec3d(0.004, 0., 0.113)
    eye = target + Gf.Vec3d(0, -0.090, 0)
    camera.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(eye, target, Gf.Vec3d(0,0,1)).GetInverse())
    stage.GetRootLayer().Save()
    check = Usd.Stage.Open(str(out.resolve()))
    for label, xyz, times, dt, command, origin in panels:
        np.testing.assert_allclose(origin, panels[0][-1])
        np.testing.assert_allclose(command, panels[0][-2])
        assert dt == panels[0][3]
        pts = UsdGeom.Mesh.Get(check, "/World/"+label+"_Rod").GetPointsAttr()
        assert len(pts.GetTimeSamples()) == len(times)
        for j, t in enumerate(pts.GetTimeSamples()):
            centers = np.array(pts.Get(t)).reshape(48, 16, 3).mean(axis=1)
            np.testing.assert_allclose(centers, xyz[times[j]], atol=1e-7)
        print(label, "verified", len(times), "poses", flush=True)


if __name__ == "__main__":
    main()
