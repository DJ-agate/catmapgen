import omni.ext
import omni.usd
import omni.kit.app
from pxr import Sdf


class Extension(omni.ext.IExt):
    def on_startup(self, ext_id):
        self._last_stage_id = None
        self._update_sub = omni.kit.app.get_app().get_update_event_stream().create_subscription_to_pop(
            self._on_update
        )
        print("[Catmapgen] Persistent transform repair enabled.")

    def _on_update(self, event):
        try:
            stage = omni.usd.get_context().get_stage()
            if stage is None:
                return

            root = stage.GetRootLayer()
            stage_id = root.identifier
            if self._last_stage_id == stage_id:
                return

            path = Sdf.Path("/World/Catheter")
            root_spec = root.GetPrimAtPath(path)
            if root_spec is None:
                return

            root_prop = root_spec.properties.get("xformOp:translate")
            if root_prop is None or root_prop.default is None:
                return

            root_value = tuple(float(v) for v in root_prop.default)
            expected = (0.0, 0.0, -0.140875)
            if any(abs(a - b) > 1e-5 for a, b in zip(root_value, expected)):
                self._last_stage_id = stage_id
                print(f"[Catmapgen] Root transform differs from expected; left unchanged: {root_value}")
                return

            session = stage.GetSessionLayer()
            session_spec = Sdf.Find(session.identifier, path)
            session_prop = session_spec.properties.get("xformOp:translate") if session_spec else None

            if session_prop is not None and session_prop.default is not None:
                session_value = tuple(float(v) for v in session_prop.default)
                if all(abs(v) < 1e-6 for v in session_value):
                    session_spec.RemoveProperty(session_prop)
                    print("[Catmapgen] Removed stale /World/Catheter session translation override.")
                else:
                    print(f"[Catmapgen] Session override not zero; left unchanged: {session_value}")
            else:
                print("[Catmapgen] No catheter session translation override found.")

            composed = stage.GetPrimAtPath(path).GetAttribute("xformOp:translate").Get()
            print(f"[Catmapgen] Composed catheter translation: {composed}")
            self._last_stage_id = stage_id

        except Exception as exc:
            print(f"[Catmapgen] Transform repair error: {exc}")

    def on_shutdown(self):
        self._update_sub = None
