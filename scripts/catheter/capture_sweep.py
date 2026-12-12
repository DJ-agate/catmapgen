"""Open the saved USD in Isaac Sim and capture fixed-camera views of three measured frames."""
from pathlib import Path
import sys

from isaacsim import SimulationApp

scene = Path(sys.argv[1]).resolve()
app = SimulationApp({"headless": False, "width": 1280, "height": 720, "multi_gpu": False})
try:
    import omni.usd
    import omni.timeline
    from omni.kit.viewport.utility import get_active_viewport, capture_viewport_to_file

    context = omni.usd.get_context()
    if not context.open_stage(str(scene)):
        raise RuntimeError(scene)
    for _ in range(15):
        app.update()
    stage = context.get_stage()
    vp = get_active_viewport()
    vp.camera_path = "/World/Case8Camera"
    vp.set_texture_resolution((1280, 720))
    timeline = omni.timeline.get_timeline_interface()
    timeline.pause()
    context.get_selection().set_selected_prim_paths([], True)
    for label, fraction in (("start", 0), ("middle", 0.5), ("end", 1)):
        seconds = stage.GetEndTimeCode() * fraction / stage.GetTimeCodesPerSecond()
        timeline.set_current_time(seconds)
        for _ in range(60):
            app.update()
        if abs(timeline.get_current_time()-seconds) > 1e-4:
            raise RuntimeError("Timeline did not reach requested pose")
        path = scene.with_name(scene.stem + "_" + label + ".png")
        cap = capture_viewport_to_file(vp, str(path))
        for _ in range(75):
            app.update()
        if not path.is_file() or path.stat().st_size < 2048:
            raise RuntimeError(f"Missing or empty capture {path}")
        print("CAPTURED", seconds, path, path.stat().st_size, flush=True)
finally:
    app.close()
