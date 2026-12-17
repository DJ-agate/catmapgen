"""Repair Mahmoud's scene references and create a reproducible visual starting pose.
This prepares geometry only; it does not implement catheter mechanics or open vessel caps.
"""
from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom

ROOT = Path(__file__).resolve().parents[2]
SCENE = ROOT / 'isaac_sim/scenes/topcow_anatomy_mahmoud.usd'
ASSET = ROOT / 'isaac_sim/catheter/usd/tenzing7_distal_segment.usd'
REF = '../catheter/usd/tenzing7_distal_segment.usd'

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def world_points(prim):
    transform = UsdGeom.XformCache().GetLocalToWorldTransform(prim)
    return np.array([transform.Transform(Gf.Vec3d(*map(float, p)))
                     for p in UsdGeom.Mesh(prim).GetPointsAttr().Get()])

def main():
    branch = subprocess.check_output(['git', 'branch', '--show-current'], cwd=ROOT, text=True).strip()
    if branch != 'mahmoud-edits':
        raise RuntimeError('Run this on mahmoud-edits; current branch: ' + branch)
    originals = [ROOT / 'isaac_sim/scenes/topcow_anatomy.usd',
                 ROOT / 'isaac_sim/scenes/topcow_anatomy_portable.usd', ASSET]
    before = {p: digest(p) for p in originals}
    backup = ROOT / '.git/mahmoud-scene-before-repair.usd'
    if not backup.exists():
        shutil.copy2(SCENE, backup)
    stage = Usd.Stage.Open(str(SCENE))
    stage.SetEditTarget(stage.GetRootLayer())
    if not np.isclose(UsdGeom.GetStageMetersPerUnit(stage), 1.0):
        raise RuntimeError('Expected scene coordinates in meters')
    anatomy = [p for p in stage.Traverse()
               if p.GetTypeName() == 'Mesh' and str(p.GetPath()).startswith('/World/TopCoW/')]
    anatomy_before = {str(p.GetPath()): world_points(p) for p in anatomy}
    ba = next(p for p in anatomy if '/BA/' in str(p.GetPath()))
    vertices = world_points(ba)
    zmin = vertices[:, 2].min()
    cap = vertices[np.isclose(vertices[:, 2], zmin, atol=1e-7, rtol=0)]
    inlet = cap.mean(axis=0)
    slab = vertices[(vertices[:, 2] > zmin + 0.0015) &
                    (vertices[:, 2] < zmin + 0.0030)]
    if len(cap) < 3 or len(slab) < 3:
        raise RuntimeError('Cannot infer a stable inferior BA entry pose')
    direction = slab.mean(axis=0) - inlet
    direction /= np.linalg.norm(direction)
    source = Usd.Stage.Open(str(ASSET))
    source_mesh = next(p for p in source.Traverse() if p.GetTypeName() == 'Mesh')
    raw = world_points(source_mesh)
    config = json.loads((ROOT / 'isaac_sim/catheter/tenzing7_config.json').read_text())
    length_mm = float(config['assumptions']['simulation_segment_length_mm'])
    diameter_mm = float(config['regulatory_reference']['shaft_outer_diameter_mm'])
    if not np.isclose(np.ptp(raw[:, 2]), length_mm, atol=1e-4):
        raise RuntimeError('Mesh axial length does not match the millimeter configuration')
    if not np.isclose(np.ptp(raw[:, 0]), diameter_mm, atol=1e-4):
        raise RuntimeError('Mesh shaft width does not match the configured diameter')
    scale = 0.001
    tip_local = Gf.Vec3d(0, 0, float(raw[:, 2].max()))
    tip_target = inlet - 0.001 * direction
    rotation = Gf.Rotation(Gf.Vec3d(0, 0, 1), Gf.Vec3d(*map(float, direction)))
    translation = tip_target - np.array(rotation.TransformDir(tip_local * scale))
    graph = stage.GetPrimAtPath('/World/PushGraph')
    if graph:
        graph.SetActive(False)  # Retain the old animation graph without allowing pose resets.
    catheter = stage.GetPrimAtPath('/World/Catheter')
    catheter.GetReferences().ClearReferences()
    catheter.GetReferences().AddReference(REF, Sdf.Path('/World/tenzing7_distal_segment'))
    xf = UsdGeom.Xformable(catheter)
    xf.ClearXformOpOrder()
    translate = UsdGeom.XformOp(catheter.GetAttribute('xformOp:translate'))
    size = UsdGeom.XformOp(catheter.GetAttribute('xformOp:scale'))
    orient_attr = catheter.GetAttribute('xformOp:orient')
    orient = UsdGeom.XformOp(orient_attr) if orient_attr else xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
    translate.Set(Gf.Vec3d(*map(float, translation)))
    orient.Set(Gf.Quatf(rotation.GetQuat()) if orient.GetPrecision() == UsdGeom.XformOp.PrecisionFloat else rotation.GetQuat())
    size.Set(Gf.Vec3f(scale, scale, scale))
    xf.SetXformOpOrder([translate, orient, size])
    catheter.SetCustomDataByKey('mahmoudSetup', 'Visual geometry setup: tip 1 mm outside inferior BA cap; no contact physics. Mesh coordinates interpreted as mm from generator/config.')
    meshes = [p for p in Usd.PrimRange(catheter) if p.GetTypeName() == 'Mesh']
    if len(meshes) != 1:
        raise RuntimeError('Expected one resolved catheter mesh')
    UsdGeom.Gprim(meshes[0]).CreateDisplayColorAttr().Set([Gf.Vec3f(0.1, 0.7, 1.0)])
    actual_tip = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(catheter).Transform(tip_local))
    if not np.allclose(actual_tip, tip_target, atol=1e-7, rtol=0):
        raise RuntimeError('Catheter tip transform verification failed')
    for p in anatomy:
        if not np.array_equal(world_points(p), anatomy_before[str(p.GetPath())]):
            raise RuntimeError('Anatomy moved during setup')
    stage.GetRootLayer().Save()
    for p, sha in before.items():
        if digest(p) != sha:
            raise RuntimeError('Shared source asset changed: ' + str(p))
    print('PASS: catheter reference resolves to the local repository asset')
    print('PASS: physical segment length = 100 mm; shaft diameter = 1.5748 mm')
    print('PASS: all anatomy vertices and shared source files unchanged')
    print('PASS: actual tip matches target within 0.0001 mm')
    print('ENTRY CAP CENTER m:', inlet.tolist())
    print('INWARD AXIS:', direction.tolist())
    print('TIP POSITION m:', actual_tip.tolist())
    print('Saved:', SCENE)
    print('LIMIT: inferior vessel cap remains closed; mechanics and contact are not configured')

if __name__ == '__main__':
    main()
