"""Load the prepared contact scene in an already-started Isaac Sim GUI; keep it paused."""
from pathlib import Path
import json
import asyncio
import omni.kit.app
import omni.usd
import omni.timeline

async def preview():
    application=omni.kit.app.get_app()
    for _ in range(30): await application.next_update_async()
    scene=Path(__file__).resolve().parents[2]/'isaac_sim/scenes/topcow_contact_mahmoud.usda'
    result=await omni.usd.get_context().open_stage_async(str(scene))
    for _ in range(30): await application.next_update_async()
    omni.timeline.get_timeline_interface().stop()
    from isaacsim.core.utils.viewports import set_camera_view
    report=json.loads((scene.parents[2]/'diagnostics/mahmoud_contact_geometry.json').read_text())
    inlet=[t+0.001*d for t,d in zip(report['tip_position_m'],report['direction'])]
    eye=[v+o for v,o in zip(inlet,[0.014,-0.020,-0.012])]
    target=[v+0.002*d for v,d in zip(inlet,report['direction'])]
    set_camera_view(eye=eye,target=target)
    omni.usd.get_context().get_selection().set_selected_prim_paths([],True)
    print('MAHMOUD_CONTACT_PREVIEW_READY',result,flush=True)

asyncio.ensure_future(preview())
