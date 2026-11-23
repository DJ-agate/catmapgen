"""Headless PhysX checks for the provisional contact scene; simulation output is never saved to USD."""
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'width':640,'height':480,'anti_aliasing':0})
import carb
from pathlib import Path
import json
import hashlib
import traceback
import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, PhysicsSchemaTools
import omni.usd
from omni.physx import get_physx_interface, get_physx_simulation_interface

ROOT=Path(__file__).resolve().parents[2]
SCENE=ROOT/'isaac_sim/scenes/topcow_contact_mahmoud.usda'
REPORT=ROOT/'diagnostics/mahmoud_contact_smoke.json'
GEO=json.loads((ROOT/'diagnostics/mahmoud_contact_geometry.json').read_text())
CFG=GEO['config']; DT=1.0/CFG['physics_steps_per_second']
DIRECTION=np.array(GEO['direction'])
LATERAL=np.array([1.,0,0])-DIRECTION*DIRECTION[0]
LATERAL/=np.linalg.norm(LATERAL)
HALF=GEO['segment_length_m']/2
PI=get_physx_interface(); PSI=get_physx_simulation_interface()
PI.overwrite_gpu_setting(0); PI.overwrite_solver_type(1)
RESULTS={'model':CFG['label'],'backend':'CPU PhysX TGS','physics_dt_s':DT,'cases':{},'all_passed':False}
TRACKED=[SCENE,ROOT/'isaac_sim/scenes/topcow_anatomy_mahmoud.usd',ROOT/'isaac_sim/catheter/usd/tenzing7_distal_segment.usd']
HASHES={p:hashlib.sha256(p.read_bytes()).hexdigest() for p in TRACKED}

def save_report():
    REPORT.write_text(json.dumps(RESULTS,indent=2)+chr(10))

def pose(path):
    value=PI.get_rigidbody_transformation(str(path))
    if not value.get('ret_val',False): raise RuntimeError('PhysX body not found: '+str(path))
    p=np.array(value['position']); r=value['rotation']
    if not np.isfinite(p).all(): raise RuntimeError('Non-finite rigid body pose')
    q=Gf.Quatd(float(r[3]),Gf.Vec3d(*map(float,r[:3])))
    return p,Gf.Rotation(q)

def tip(path):
    p,r=pose(path)
    return p+np.array(r.TransformDir(Gf.Vec3d(0,0,HALF)))

def joint_gap(paths):
    states=[pose(p) for p in paths]
    gaps=[]
    for (p0,r0),(p1,r1) in zip(states,states[1:]):
        a=p0+np.array(r0.TransformDir(Gf.Vec3d(0,0,HALF)))
        b=p1+np.array(r1.TransformDir(Gf.Vec3d(0,0,-HALF)))
        gaps.append(np.linalg.norm(a-b))
    return float(max(gaps,default=0))

def run_case(name,walls=True,load=False,entry_probe=False):
    print('START CASE',name,flush=True)
    ctx=omni.usd.get_context()
    if not ctx.open_stage(str(SCENE)): raise RuntimeError('Could not open contact scene')
    for _ in range(4): app.update()
    stage=ctx.get_stage(); stage.SetEditTarget(stage.GetSessionLayer())
    paths=[f'/World/CatheterPhysics/link_{i:03d}' for i in range(CFG['links'])]
    if not walls:
        for p in stage.Traverse():
            if str(p.GetPath()).startswith('/World/TopCoW/') and p.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Set(False)
    if entry_probe:
        stage.GetPrimAtPath('/World/CatheterPhysics').SetActive(False)
        ball=UsdGeom.Sphere.Define(stage,'/World/EntryProbe')
        ball.CreateRadiusAttr(0.00025)
        UsdGeom.Xformable(ball).AddTranslateOp().Set(Gf.Vec3d(*GEO['tip_position_m']))
        rb=UsdPhysics.RigidBodyAPI.Apply(ball.GetPrim())
        rb.CreateVelocityAttr(Gf.Vec3f(*map(float,DIRECTION*0.005)))
        UsdPhysics.MassAPI.Apply(ball.GetPrim()).CreateMassAttr(1e-6)
        UsdPhysics.CollisionAPI.Apply(ball.GetPrim())
        ball.GetPrim().AddAppliedSchema('PhysxCollisionAPI')
        ball.GetPrim().CreateAttribute('physxCollision:contactOffset',Sdf.ValueTypeNames.Float,custom=False).Set(CFG['contact_offset_m'])
        ball.GetPrim().CreateAttribute('physxCollision:restOffset',Sdf.ValueTypeNames.Float,custom=False).Set(0.)
        ball.GetPrim().AddAppliedSchema('PhysxContactReportAPI')
        ball.GetPrim().CreateAttribute('physxContactReport:threshold',Sdf.ValueTypeNames.Float,custom=False).Set(0.)
        paths=['/World/EntryProbe']; duration=0.4
    else:
        duration=1.0
        if load:
            for p in paths:
                a=stage.GetPrimAtPath(p).GetAttribute('xformOp:translate')
                a.Set(Gf.Vec3d(*(np.array(a.Get())+DIRECTION*0.003)))
    contacts={'events':0,'points':0,'pairs':set(),'total_impulse_Ns':0.}
    def on_contacts(headers,data):
        for h in headers:
            c0=str(PhysicsSchemaTools.intToSdfPath(h.collider0)); c1=str(PhysicsSchemaTools.intToSdfPath(h.collider1))
            if '/World/TopCoW/' not in c0 and '/World/TopCoW/' not in c1: continue
            contacts['events']+=1; contacts['points']+=h.num_contact_data
            contacts['pairs'].add((c0,c1))
            for k in range(h.contact_data_offset,h.contact_data_offset+h.num_contact_data):
                contacts['total_impulse_Ns']+=float(np.linalg.norm(data[k].impulse))
    sub=PSI.subscribe_contact_report_events(on_contacts)
    PI.set_simulation_layer(stage.GetSessionLayer().identifier)
    PI.start_simulation(); PI.force_load_physics_from_usd()
    initial=np.array([pose(p)[0] for p in paths])
    initial_tip=initial[-1] if entry_probe else tip(paths[-1])
    max_gap=0.; max_drift=0.; trajectory=[]
    for i in range(round(duration/DT)):
        if load:
            force=carb.Float3(*map(float,LATERAL*1e-5))
            point=carb.Float3(*map(float,tip(paths[-1])))
            body_id=PhysicsSchemaTools.sdfPathToInt(Sdf.Path(paths[-1]))
            PSI.apply_force_at_pos(ctx.get_stage_id(),body_id,force,point,'Force')
        PI.update_simulation(DT,i*DT)
        PI.update_transformations(False,True,True)
        if i%10==0:
            pt=pose(paths[-1])[0] if entry_probe else tip(paths[-1])
            trajectory.append([float((i+1)*DT),*map(float,pt)])
            max_drift=max(max_drift,float(np.linalg.norm(np.array([pose(p)[0] for p in paths])-initial,axis=1).max()))
            if not entry_probe: max_gap=max(max_gap,joint_gap(paths))
    final=np.array([pose(p)[0] for p in paths])
    final_tip=final[-1] if entry_probe else tip(paths[-1])
    result={'duration_s':duration,'walls_enabled':walls,'tip_load_N':1e-5 if load else 0.,
            'initial_tip_m':initial_tip.tolist(),'final_tip_m':final_tip.tolist(),
            'max_body_displacement_m':max(max_drift,float(np.linalg.norm(final-initial,axis=1).max())),
            'lateral_tip_displacement_m':float((final_tip-initial_tip)@LATERAL),
            'axial_tip_displacement_m':float((final_tip-initial_tip)@DIRECTION),
            'max_joint_gap_m':max_gap,
            'contact_events':contacts['events'],'contact_points':contacts['points'],
            'contact_pairs':[list(p) for p in sorted(contacts['pairs'])],
            'total_impulse_Ns':contacts['total_impulse_Ns'],'trajectory_time_xyz_m':trajectory}
    PI.reset_simulation(); PI.release_physics_objects(); sub=None
    RESULTS['cases'][name]=result; save_report()
    print('CASE RESULT',name,{k:v for k,v in result.items() if k not in ('trajectory_time_xyz_m','contact_pairs')},flush=True)
    return result

try:
    rest=run_case('rest_stability')
    entry=run_case('open_inlet_probe',entry_probe=True)
    wall=run_case('loaded_catheter_with_walls',load=True)
    free=run_case('loaded_catheter_without_walls',walls=False,load=True)
    checks={
        'rest_drift_below_0_1_mm':rest['max_body_displacement_m']<1e-4,
        'probe_crosses_open_inlet':entry['axial_tip_displacement_m']>0.0018,
        'wall_contact_reported':wall['contact_points']>0 and wall['total_impulse_Ns']>0,
        'no_wall_control_has_no_wall_contacts':free['contact_points']==0,
        'wall_reduces_lateral_travel':free['lateral_tip_displacement_m']>wall['lateral_tip_displacement_m']+0.0001,
        'joint_gaps_below_0_1_mm':max(wall['max_joint_gap_m'],free['max_joint_gap_m'])<1e-4,
        'no_source_or_saved_scene_writes':all(hashlib.sha256(p.read_bytes()).hexdigest()==sha for p,sha in HASHES.items())}
    RESULTS['checks']=checks; RESULTS['all_passed']=all(checks.values())
    save_report(); print('CHECKS',checks,flush=True)
    if not RESULTS['all_passed']: raise RuntimeError('One or more contact checks failed; see report')
    print('ALL CONTACT CHECKS PASSED',flush=True)
except Exception as e:
    RESULTS['error']=str(e); RESULTS['traceback']=traceback.format_exc(); save_report()
    print(RESULTS['traceback'],flush=True)
    raise
finally:
    PI.release_physics_objects()
    app.close()
