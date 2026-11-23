# Provisional catheter contact baseline

Branch: mahmoud-edits. Scene: isaac_sim/scenes/topcow_contact_mahmoud.usda.
The contact scene is a separate USD layer over topcow_anatomy_mahmoud.usd.
It changes no shared mesh, catheter asset, original scene, or repaired base scene.

## Commands from the repository root

    bash scripts/catheter/contact_workflow.sh build
    bash scripts/catheter/contact_workflow.sh test
    bash scripts/catheter/contact_workflow.sh preview

Build overwrites the generated contact scene and geometry report. Test runs a headless
Isaac Sim instance. Preview requires an MSI GPU desktop and opens a separate GUI,
paused, so an existing editor's unsaved state can be preserved. The existing MSI
container at ~/i4h-v071/isaac-lab_2.3.2.sif is required.

## Geometry and mechanics

The builder removes the inferior flat BA cap only. It checks that the resulting
opening has one boundary loop with every boundary vertex of degree two and no
non-manifold edges. Vessel vertices do not move. Triangle winding faces inward
for lumen contact, while double-sided rendering preserves outside visibility.
Other vessel caps and junction surfaces remain and can obstruct deeper navigation.

Twelve static triangle-mesh colliders retain vessel concavities. A convex hull
would fill the lumen and is deliberately not used. The original catheter visual
mesh is hidden only in this layer. The mechanical proxy consists of 50 solid
capsules, 2 mm per segment, with a stepped approximation of the distal taper.
Its internal lumen is not modeled. The proximal segment is kinematic and held fixed;
49 D6 joints lock relative translation and twist and permit bending about two axes.
Zero-angle spring/damper drives provide a provisional elastic response.

All mechanical settings are explicit in contact_proxy_config.json. They are modeling
choices, not measured Tenzing 7 material properties: masses, bending gains, angular
limits, friction, and zero gravity require calibration and sensitivity analysis before
any physiological or clinical accuracy claim. The scene uses meters, kilograms,
CPU PhysX TGS, CCD on dynamic links, and 240 physics steps per second.

## Meaningful validation

The runtime checker uses manual PhysX steps and live rigid-body poses. It records:

1. Unforced chain stability and joint gaps.
2. A small sphere moving through the open inlet.
3. The inserted catheter proxy under a lateral tip load with vessel walls enabled.
4. The identical load with vessel collisions disabled as a negative control.

The force is applied at every physics step. No body is teleported during dynamics.
The loaded cases use a 3 mm initial insertion shift; the saved preview starts with
the tip outside the inlet. Test loads are diagnostic and are not a proposed actuation
comparison. Contact callbacks provide collider identities, point counts, and impulses.
The report checks that source assets and saved scene files are unchanged by testing.

Results and sampled trajectories: diagnostics/mahmoud_contact_smoke.json.
Geometry/topology and parameter record: diagnostics/mahmoud_contact_geometry.json.
Only all_passed=true in the runtime report indicates a successful test run.

## Next milestone

Implement one-axis base advancement and repeatable resets, log tip trajectories,
check inlet and junction geometry, then agree on matched inputs/outputs with the
team's World Model. This baseline does not establish navigation success or accuracy.

## Primary API references

- https://docs.isaacsim.omniverse.nvidia.com/5.1.0/physics/simulation_fundamentals.html
- https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.0/dev_guide/rigid_bodies_articulations/joints.html
- https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.3/extensions/runtime/source/omni.physx/docs/api/python.html
