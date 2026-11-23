# Mahmoud: catheter contact baseline

This branch adds an isolated Isaac Sim contact baseline for team review. It does not establish catheter navigation performance or a World Model comparison.

## Completed changes

- Added `isaac_sim/scenes/topcow_anatomy_mahmoud.usd`: repaired the catheter reference, applied the millimeter-to-meter scale, and placed the tip 1 mm outside the inferior basilar artery (BA) inlet. Disabled the inherited animation graph that reset the starting pose.
- Added `isaac_sim/scenes/topcow_contact_mahmoud.usda` as a separate override layer. Shared anatomy meshes, catheter assets, and original team scenes are unchanged.
- Opened the inferior BA cap in the override only: removed 51 triangles, leaving one 17-edge boundary loop with no nonmanifold edges. Other caps remain.
- Added static triangle-mesh collision for the 12 vessel components, with inward-facing lumen surfaces.
- Added a provisional catheter proxy with 50 capsule links, 49 bending joints, a fixed proximal link, and a 240 Hz physics step. Parameters are recorded in `scripts/catheter/contact_proxy_config.json`.
- Added reproducible build, test, and preview scripts, documentation, topology diagnostics, and sampled physics results.

## Recorded verification

The existing Isaac Sim 5.1 runtime report in `diagnostics/mahmoud_contact_smoke.json` has `all_passed: true`. It checks chain stability, passage of a small probe through the inlet, wall contact, an identical no-wall negative control, joint gaps, and unchanged source/saved scene files.

Under the diagnostic 10-micronewton lateral tip load, recorded lateral tip motion was approximately 1.36 mm with walls versus 46.31 mm without walls. Contact callbacks identified the distal capsule and BA wall. These values demonstrate contact behavior in this test; they are not calibrated device performance results.

## Run from the repository root

```bash
bash scripts/catheter/prepare_mahmoud_scene.sh
bash scripts/catheter/contact_workflow.sh build
bash scripts/catheter/contact_workflow.sh test
bash scripts/catheter/contact_workflow.sh preview
```

The wrappers use the existing MSI Isaac Sim container setup; see [setup](scripts/catheter/README_mahmoud_setup.md) and [contact baseline details](scripts/catheter/README_contact_baseline.md) for environment requirements and implementation details.

## Limitations and remaining work

The capsule chain is a solid, uncalibrated mechanical proxy, not a validated continuum model of Tenzing 7. Mass, stiffness, damping, friction, and solver settings are provisional. The current baseline has no forward actuation or full navigation experiment. Remaining vessel caps and junction geometry may block deeper motion. Controlled base advancement, repeatable resets, calibration, and agreed World Model inputs/outputs remain future work. Team ownership of those tasks still needs agreement.
