"""Build a separate, provisional segmented-catheter contact scene. No source assets are rewritten."""
from pathlib import Path
from collections import Counter, defaultdict
import hashlib
import json
import subprocess
import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'isaac_sim/scenes/topcow_contact_mahmoud.usda'
BASE=ROOT/'isaac_sim/scenes/topcow_anatomy_mahmoud.usd'
CONFIG=ROOT/'scripts/catheter/contact_proxy_config.json'

def checksum(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def attrs(prim,schema,items):
    prim.AddAppliedSchema(schema)
    for name,kind,value in items:
        prim.CreateAttribute(name,kind,custom=False).Set(value)

def world_points(prim):
    tf=UsdGeom.XformCache().GetLocalToWorldTransform(prim)
    return np.array([tf.Transform(Gf.Vec3d(*map(float,p))) for p in UsdGeom.Mesh(prim).GetPointsAttr().Get()])

def edge_report(faces):
    edges=Counter(tuple(sorted((int(a),int(b)))) for f in faces for a,b in zip(f,np.roll(f,-1)))
    boundary=[e for e,n in edges.items() if n==1]
    adj=defaultdict(set)
    for a,b in boundary:
        adj[a].add(b); adj[b].add(a)
    remaining=set(adj); loops=0
    while remaining:
        todo=[remaining.pop()]; loops+=1
        while todo:
            for b in adj[todo.pop()]:
                if b in remaining:
                    remaining.remove(b); todo.append(b)
    return dict(boundary_edges=len(boundary),boundary_loops=loops,
                boundary_vertex_degrees=sorted(set(map(len,adj.values()))),
                nonmanifold_edges=sum(n>2 for n in edges.values()))

def collision(prim,cfg):
    UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
    attrs(prim,'PhysxCollisionAPI',[
        ('physxCollision:contactOffset',Sdf.ValueTypeNames.Float,cfg['contact_offset_m']),
        ('physxCollision:restOffset',Sdf.ValueTypeNames.Float,cfg['rest_offset_m'])])

def main():
    branch=subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip()
    if branch!='mahmoud-edits': raise RuntimeError('Expected mahmoud-edits branch')
    cfg=json.loads(CONFIG.read_text())
    sources=[p for p in (ROOT/'isaac_sim').rglob('*') if p.suffix in ('.usd','.obj')]
    before={p:checksum(p) for p in sources}
    if OUT.exists(): OUT.unlink()
    stage=Usd.Stage.CreateNew(str(OUT))
    stage.GetRootLayer().subLayerPaths=['topcow_anatomy_mahmoud.usd']
    stage.SetEditTarget(stage.GetRootLayer())
    UsdGeom.SetStageMetersPerUnit(stage,1.0)
    UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z)
    UsdPhysics.SetStageKilogramsPerUnit(stage,1.0)
    stage.SetTimeCodesPerSecond(60); stage.SetStartTimeCode(0); stage.SetEndTimeCode(600)
    graph=stage.GetPrimAtPath('/World/PushGraph')
    if graph: graph.SetActive(False)
    meshes=[p for p in stage.Traverse() if p.GetTypeName()=='Mesh' and str(p.GetPath()).startswith('/World/TopCoW/')]
    before_points={str(p.GetPath()):world_points(p) for p in meshes}
    material=UsdShade.Material.Define(stage,'/World/ContactMaterial')
    pm=UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    pm.CreateStaticFrictionAttr(cfg['static_friction']); pm.CreateDynamicFrictionAttr(cfg['dynamic_friction'])
    pm.CreateRestitutionAttr(cfg['restitution'])
    summary={'model':cfg['label'],'walls':[],'source_files_unchanged':False}
    for p in meshes:
        mesh=UsdGeom.Mesh(p); vertices=world_points(p)
        counts=np.array(mesh.GetFaceVertexCountsAttr().Get())
        if not np.all(counts==3): raise RuntimeError('Expected triangulated vessel meshes')
        faces=np.array(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1,3)
        old_faces=len(faces)
        center=vertices.mean(0); v=vertices-center
        volume=float(np.einsum('ij,ij->i',v[faces[:,0]],np.cross(v[faces[:,1]],v[faces[:,2]])).sum()/6)
        if abs(volume)<1e-16: raise RuntimeError('Cannot determine vessel winding')
        if volume>0: faces=faces[:,[0,2,1]]
        removed=0
        if '/BA/' in str(p.GetPath()):
            if edge_report(faces)['boundary_edges']!=0: raise RuntimeError('BA input is already open; inspect before rebuilding')
            zmin=vertices[:,2].min()
            on_cap=np.isclose(vertices[:,2],zmin,atol=1e-7,rtol=0)
            cap_faces=on_cap[faces].all(axis=1)
            removed=int(cap_faces.sum())
            if not removed: raise RuntimeError('No planar inferior BA cap found')
            faces=faces[~cap_faces]
            edge=edge_report(faces)
            if edge['boundary_loops']!=1 or edge['boundary_vertex_degrees']!=[2] or edge['nonmanifold_edges']:
                raise RuntimeError('Opening failed manifold boundary validation: '+str(edge))
            summary['inlet']={'mesh_path':str(p.GetPath()),'removed_triangles':removed,**edge}
        mesh.CreateFaceVertexCountsAttr().Set([3]*len(faces))
        mesh.CreateFaceVertexIndicesAttr().Set(faces.flatten().tolist())
        mesh.CreateOrientationAttr('rightHanded'); mesh.CreateDoubleSidedAttr(True)
        for name in ('normals','primvars:st','primvars:st:indices'):
            a=p.GetAttribute(name)
            if a: a.Block()
        collision(p,cfg)
        UsdPhysics.MeshCollisionAPI.Apply(p).CreateApproximationAttr('none')
        UsdShade.MaterialBindingAPI.Apply(p).Bind(material,materialPurpose='physics')
        summary['walls'].append({'path':str(p.GetPath()),'triangles':len(faces),'removed_triangles':removed,'winding':'inward'})
    source_cat=stage.GetPrimAtPath('/World/Catheter')
    transform=UsdGeom.XformCache().GetLocalToWorldTransform(source_cat)
    base=np.array(transform.Transform(Gf.Vec3d(0,0,0)))
    tip=np.array(transform.Transform(Gf.Vec3d(0,0,100)))
    direction=(tip-base)/np.linalg.norm(tip-base)
    quat=Gf.Quatf(Gf.Rotation(Gf.Vec3d(0,0,1),Gf.Vec3d(*map(float,direction))).GetQuat())
    UsdGeom.Imageable(source_cat).CreateVisibilityAttr('invisible')
    UsdGeom.Xform.Define(stage,'/World/CatheterPhysics')
    segment=cfg['length_m']/cfg['links']
    body_paths=[]
    for i in range(cfg['links']):
        z=(i+0.5)*segment
        taper=max(0.0,(z-(cfg['length_m']-cfg['taper_length_m']))/cfg['taper_length_m'])
        radius=cfg['shaft_radius_m']+taper*(cfg['tip_radius_m']-cfg['shaft_radius_m'])
        capsule=UsdGeom.Capsule.Define(stage,f'/World/CatheterPhysics/link_{i:03d}')
        capsule.CreateAxisAttr('Z'); capsule.CreateRadiusAttr(radius)
        capsule.CreateHeightAttr(segment-2*radius)
        capsule.CreateDisplayColorAttr().Set([Gf.Vec3f(0.08,0.65,0.95)])
        x=UsdGeom.Xformable(capsule)
        x.AddTranslateOp().Set(Gf.Vec3d(*map(float,base+direction*z)))
        x.AddOrientOp().Set(quat)
        p=capsule.GetPrim(); body_paths.append(p.GetPath())
        rb=UsdPhysics.RigidBodyAPI.Apply(p); rb.CreateRigidBodyEnabledAttr(True)
        rb.CreateKinematicEnabledAttr(i==0)
        mass=UsdPhysics.MassAPI.Apply(p); mass.CreateMassAttr(cfg['mass_per_link_kg'])
        mass.CreateCenterOfMassAttr(Gf.Vec3f(0))
        inertia_xy=cfg['mass_per_link_kg']*(3*radius**2+segment**2)/12
        inertia_z=0.5*cfg['mass_per_link_kg']*radius**2
        mass.CreateDiagonalInertiaAttr(Gf.Vec3f(inertia_xy,inertia_xy,inertia_z))
        attrs(p,'PhysxRigidBodyAPI',[
            ('physxRigidBody:disableGravity',Sdf.ValueTypeNames.Bool,True),
            ('physxRigidBody:enableCCD',Sdf.ValueTypeNames.Bool,i!=0),
            ('physxRigidBody:solverPositionIterationCount',Sdf.ValueTypeNames.Int,cfg['solver_position_iterations']),
            ('physxRigidBody:solverVelocityIterationCount',Sdf.ValueTypeNames.Int,cfg['solver_velocity_iterations']),
            ('physxRigidBody:maxDepenetrationVelocity',Sdf.ValueTypeNames.Float,0.01)])
        attrs(p,'PhysxContactReportAPI',[('physxContactReport:threshold',Sdf.ValueTypeNames.Float,0.0)])
        collision(p,cfg)
        UsdShade.MaterialBindingAPI.Apply(p).Bind(material,materialPurpose='physics')
        if i:
            j=UsdPhysics.Joint.Define(stage,f'/World/CatheterPhysics/joint_{i:03d}')
            j.CreateBody0Rel().SetTargets([body_paths[i-1]]); j.CreateBody1Rel().SetTargets([body_paths[i]])
            j.CreateLocalPos0Attr(Gf.Vec3f(0,0,segment/2)); j.CreateLocalPos1Attr(Gf.Vec3f(0,0,-segment/2))
            j.CreateLocalRot0Attr(Gf.Quatf(1)); j.CreateLocalRot1Attr(Gf.Quatf(1))
            j.CreateCollisionEnabledAttr(False)
            for axis in ('transX','transY','transZ','rotZ'):
                limit=UsdPhysics.LimitAPI.Apply(j.GetPrim(),axis)
                limit.CreateLowAttr(1.0); limit.CreateHighAttr(-1.0)
            for axis in ('rotX','rotY'):
                limit=UsdPhysics.LimitAPI.Apply(j.GetPrim(),axis)
                limit.CreateLowAttr(-cfg['bending_limit_degrees']); limit.CreateHighAttr(cfg['bending_limit_degrees'])
            for axis in ('rotX','rotY','rotZ'):
                drive=UsdPhysics.DriveAPI.Apply(j.GetPrim(),axis)
                drive.CreateTypeAttr('force'); drive.CreateTargetPositionAttr(0.0); drive.CreateTargetVelocityAttr(0.0)
                drive.CreateStiffnessAttr(cfg['bending_stiffness_Nm_per_degree'])
                drive.CreateDampingAttr(cfg['bending_damping_Nm_s_per_degree'])
    physics=UsdPhysics.Scene.Define(stage,'/World/PhysicsScene')
    physics.CreateGravityDirectionAttr(Gf.Vec3f(0,0,-1)); physics.CreateGravityMagnitudeAttr(0.0)
    attrs(physics.GetPrim(),'PhysxSceneAPI',[
        ('physxScene:enableCCD',Sdf.ValueTypeNames.Bool,True),
        ('physxScene:enableGPUDynamics',Sdf.ValueTypeNames.Bool,False),
        ('physxScene:solverType',Sdf.ValueTypeNames.Token,'TGS'),
        ('physxScene:broadphaseType',Sdf.ValueTypeNames.Token,'MBP'),
        ('physxScene:timeStepsPerSecond',Sdf.ValueTypeNames.UInt,cfg['physics_steps_per_second'])])
    stage.GetPrimAtPath('/World/CatheterPhysics').SetCustomDataByKey('modelNotes',cfg['label'])
    for p in meshes:
        if not np.array_equal(world_points(p),before_points[str(p.GetPath())]): raise RuntimeError('Vessel coordinates changed')
    stage.GetRootLayer().Save()
    OUT.write_text(OUT.read_text().rstrip()+chr(10))
    if any(checksum(p)!=sha for p,sha in before.items()): raise RuntimeError('A source asset changed')
    summary.update(source_files_unchanged=True,segments=cfg['links'],joints=cfg['links']-1,
                   segment_length_m=segment,base_position_m=base.tolist(),tip_position_m=tip.tolist(),
                   direction=direction.tolist(),config=cfg,scene='isaac_sim/scenes/'+OUT.name,
                   limitation='Only the inferior BA cap is opened. Other vessel caps remain; no navigation claim.')
    report=ROOT/'diagnostics/mahmoud_contact_geometry.json'
    report.write_text(json.dumps(summary,indent=2)+chr(10))
    print('CONTACT SCENE BUILT:',OUT)
    print('OPEN INLET:',summary['inlet'])
    print('CAPSULE LINKS:',cfg['links'],'D6 JOINTS:',cfg['links']-1,'STATIC WALLS:',len(meshes))
    print('SOURCE HASHES AND VESSEL COORDINATES: unchanged')

if __name__=='__main__': main()
