"""Export a self-contained USD replay of a measured trajectory in anatomical coordinates.

Only the display mesh is translucent. Every exported rod pose is from a saved frame.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdLux, UsdShade, Sdf, Vt


def tube(points, radii, sides=16):
    """Sweep circular rings along a centerline with a transported transverse axis."""
    tangent = np.gradient(points, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    angle = np.arange(sides)[:, None] * (2*np.pi/sides)
    normal = np.eye(3)[np.argmin(abs(tangent[0]))]
    rings = []
    for p, t, r in zip(points, tangent, radii):
        normal -= t * (normal @ t)
        normal /= np.linalg.norm(normal)
        rings.append(p + r * (np.cos(angle) * normal + np.sin(angle) * np.cross(t, normal)))
    i = np.arange((len(points)-1)*sides)
    j = i + 1 - sides * (i % sides == sides-1)
    quads = np.stack((i, j, j+sides, i+sides), axis=1)
    last = (len(points)-1)*sides
    return np.concatenate(rings), [list(reversed(range(sides))), *quads.tolist(), list(range(last,last+sides))]


def surface(stage, name, faces, color, opacity):
    mesh = UsdGeom.Mesh.Define(stage, "/World/" + name)
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(True)
    mesh.CreateFaceVertexCountsAttr().Set([len(face) for face in faces])
    mesh.CreateFaceVertexIndicesAttr().Set([int(i) for f in faces for i in f])
    mesh.CreateDisplayColorAttr().Set([Gf.Vec3f(*color)])
    mesh.CreateDisplayOpacityAttr().Set([opacity])
    material = UsdShade.Material.Define(stage, "/World/" + name + "Material")
    shader = UsdShade.Shader.Define(stage, str(material.GetPath()) + "/surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(opacity)
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.42)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    return mesh


def pose(mesh, vertices, time=Usd.TimeCode.Default()):
    v = np.ascontiguousarray(vertices, dtype=np.float32)
    if not np.isfinite(v).all():
        raise ValueError("Nonfinite display geometry")
    mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(v), time)
    mesh.GetExtentAttr().Set(Vt.Vec3fArray.FromNumpy(np.stack((v.min(0), v.max(0)))), time)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("mesh", type=Path)
    parser.add_argument("--run", default="reference")
    args = parser.parse_args()
    meta = json.loads((args.folder/"manifest.json").read_text())
    if hashlib.sha256(args.mesh.read_bytes()).hexdigest() != meta["mesh_sha256"]:
        raise ValueError("Wrong mesh for this trajectory")
    with np.load(args.mesh) as data, np.load(args.folder/(args.run+".npz")) as trial:
        wall, faces = data["vertices_m"], data["faces"]
        xyz = trial["frames"] @ np.asarray(meta["basis"]).T + np.asarray(meta["pose_origin_m"])
        radii = trial["radii_m"]
        np.testing.assert_allclose(xyz[:, -1]*1000, trial["tip_ras_mm"], atol=1e-5)
    dest = args.folder / (args.run + "_replay.usdc")
    stage = Usd.Stage.CreateNew(str(dest.resolve()))
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    stage.SetFramesPerSecond(30)
    stage.SetTimeCodesPerSecond(30)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode((len(xyz)-1)*meta["dt_s"]*30)
    vessel = surface(stage, "BA_PCA", faces, (0.12, 0.39, 0.65), 0.23)
    pose(vessel, wall)
    _, quads = tube(xyz[0], radii)
    rod = surface(stage, "Catheter", quads, (1.0, 0.27, 0.035), 1.0)
    # Set the default pose to the final state for viewers without a timeline.
    pose(rod, tube(xyz[-1], radii)[0])
    times = sorted(set(range(0, len(xyz), 8)) | {len(xyz)-1})
    for i in times:
        pose(rod, tube(xyz[i], radii)[0], i * meta["dt_s"] * 30)
    UsdLux.DomeLight.Define(stage, "/World/Light").CreateIntensityAttr(750.0)
    camera = UsdGeom.Camera.Define(stage, "/World/Case8Camera")
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.0001, 2.0))
    camera.CreateFocalLengthAttr(26.0)
    target = Gf.Vec3d(*((xyz[0,-1] + xyz[-1,-1]) * 0.5))
    eye = target + Gf.Vec3d(0.010, -0.064, 0.009)
    matrix = Gf.Matrix4d().SetLookAt(eye, target, Gf.Vec3d(0,0,1)).GetInverse()
    camera.AddTransformOp().Set(matrix)
    stage.GetRootLayer().Save()
    check = Usd.Stage.Open(str(dest.resolve()))
    pts = UsdGeom.Mesh.Get(check, "/World/Catheter").GetPointsAttr()
    assert len(pts.GetTimeSamples()) == len(times)
    for idx in (0, len(times)//2, len(times)-1):
        centers = np.array(pts.Get(pts.GetTimeSamples()[idx])).reshape(len(radii),16,3).mean(axis=1)
        np.testing.assert_allclose(centers, xyz[times[idx]], atol=1e-7)
    print("Replay checked", dest, len(times), "poses")


if __name__ == "__main__":
    main()
