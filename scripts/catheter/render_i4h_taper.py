"""Capture views of the solved catheter centerline in Isaac Sim."""
from pathlib import Path

import numpy as np
import omni.usd
from pxr import Gf, UsdGeom, UsdLux, UsdShade, Sdf

from isaacsim.core.utils.viewports import set_camera_view
from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport


def tube_geometry(points, radii, sides=24):
    tangents = np.gradient(points, axis=0)
    tangents /= np.linalg.norm(tangents, axis=1, keepdims=True)
    angles = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    rings = []
    normal = np.array([0., 1., 0.])
    for point, tangent, radius in zip(points, tangents, radii):
        normal -= tangent * np.dot(normal, tangent)
        normal /= np.linalg.norm(normal)
        binormal = np.cross(tangent, normal)
        rings.extend(point + radius * (np.cos(angles[:, None]) * normal +
                                       np.sin(angles[:, None]) * binormal))
    faces = [list(reversed(range(sides)))]
    for row in range(len(points) - 1):
        for j in range(sides):
            a = row * sides + j
            b = row * sides + (j + 1) % sides
            faces.append([a, b, b + sides, a + sides])
    faces.append(list(range((len(points) - 1) * sides, len(points) * sides)))
    return rings, faces


def material(stage, path, color, opacity=1.0):
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.37)
    shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(opacity)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def cutaway_vessel(vessel, origin, axis, camera_position):
    """Remove the camera-facing half of the inlet wall in the preview layer."""
    mesh = UsdGeom.Mesh(vessel)
    transform = UsdGeom.XformCache().GetLocalToWorldTransform(vessel)
    world = np.array([transform.Transform(Gf.Vec3d(*point))
                      for point in mesh.GetPointsAttr().Get()])
    faces = np.array(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    relative = world[faces].mean(axis=1) - origin
    view = camera_position - origin
    view -= axis * np.dot(view, axis)
    axial = relative @ axis
    near_side = (relative @ view > 0) & (axial > -0.002) & (axial < 0.014)
    if not near_side.any() or near_side.all():
        raise RuntimeError("Could not isolate the camera-facing inlet wall")
    visible_faces = faces[~near_side]
    mesh.GetFaceVertexCountsAttr().Set([3] * len(visible_faces))
    mesh.GetFaceVertexIndicesAttr().Set(visible_faces.ravel().tolist())


def render(app, root: Path, out: Path):
    data = np.load(out / "trajectory.npz")
    ctx = omni.usd.get_context()
    scene = root / "isaac_sim/scenes/topcow_contact_mahmoud.usda"
    if not ctx.open_stage(str(scene)):
        raise RuntimeError(f"Could not open {scene}")
    stage = ctx.get_stage()
    stage.SetEditTarget(stage.GetSessionLayer())
    UsdGeom.Imageable(stage.GetPrimAtPath("/World/CatheterPhysics")).MakeInvisible()
    vessel = stage.GetPrimAtPath("/World/TopCoW/BA/BA/BA_obj")
    UsdShade.MaterialBindingAPI.Apply(vessel).Bind(
        material(stage, "/World/DemoVesselMaterial", (0.22, 0.42, 0.57)))
    tube = UsdGeom.Mesh.Define(stage, "/World/I4HTaperedCatheter")
    tube.CreateSubdivisionSchemeAttr("none")
    UsdShade.MaterialBindingAPI.Apply(tube.GetPrim()).Bind(
        material(stage, "/World/DemoCatheterMaterial", (0.004, 0.32, 0.5)))
    dome = UsdLux.DomeLight.Define(stage, "/World/DemoLight")
    dome.CreateIntensityAttr(850)

    camera_path = "/World/DemoCamera"
    camera = UsdGeom.Camera.Define(stage, camera_path)
    camera.CreateClippingRangeAttr(Gf.Vec2f(1e-5, 10))
    camera.CreateFocalLengthAttr(28)
    vp = get_active_viewport()
    vp.camera_path = camera_path
    vp.set_texture_resolution((1600, 900))
    ctx.get_selection().set_selected_prim_paths([], True)

    frame_jobs = [
        ("01_i4h_inlet_before", 0),
        ("02_i4h_inlet_after", -1),
    ]
    origin = data["origin"]
    eye = origin + np.array([0.025, -0.040, -0.016])
    target = origin + 0.004 * data["basis"][:, 0]
    cutaway_vessel(vessel, origin, data["basis"][:, 0], eye)
    for filename, index in frame_jobs:
        vertices, faces = tube_geometry(data["xyz"][index], data["radii"])
        tube.CreatePointsAttr().Set([Gf.Vec3f(*map(float, p)) for p in vertices])
        tube.CreateFaceVertexCountsAttr().Set([len(f) for f in faces])
        tube.CreateFaceVertexIndicesAttr().Set([i for f in faces for i in f])
        set_camera_view(eye, target, camera_prim_path=camera_path)
        for _ in range(85):
            app.update()
        path = out / (filename + ".png")
        capture = capture_viewport_to_file(vp, str(path))
        for _ in range(100):
            app.update()
        if not path.is_file():
            raise RuntimeError(f"Capture did not produce {path}")
        print("CAPTURED", path, path.stat().st_size, flush=True)
