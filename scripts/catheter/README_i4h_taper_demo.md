# Isaac for Healthcare tapered catheter demonstration

This experiment uses the `XCathRodSolver` from Isaac for Healthcare Tutorials at commit
`6232f84e5c6878f5df3012b97172d6a64015ae5f`. It loads the opened basilar artery inlet from the
TopCoW 8 contact scene. The tutorial's XPBD rod dynamics and track guidance compute the
trajectory. A local adapter applies vessel clearance using one radius per rod node, and
Isaac Sim uses the same radii to draw the resulting tube.

The provisional geometry is a 100 mm modeled distal segment with a 1.5748 mm shaft diameter
and a 0.8 mm tip diameter. The last 20 mm taper linearly. The taper affects visible geometry and
wall clearance. The pinned solver uses uniform mass and stiffness settings in this demo.

## Run on MSI

Duplicate the tutorial checkout only if you don't already have a local copy:

```bash
git clone https://github.com/isaac-for-healthcare/i4h-tutorials.git ~/projects/i4h-tutorials-upstream
git -C ~/projects/i4h-tutorials-upstream checkout --detach 6232f84e5c6878f5df3012b97172d6a64015ae5f
```

In the project worktree, from an MSI GPU desktop:

```bash
bash scripts/catheter/i4h_taper_demo.sh simulate
bash scripts/catheter/i4h_taper_demo.sh check-clearance
bash scripts/catheter/i4h_taper_demo.sh render
```

Override the checkout and container paths with `I4H_TUTORIALS_DIR` and `ISAAC_CONTAINER`.
An optional second argument to each command sets the absolute output directory. The default
is `~/projects/catheter-solver-demo`. The first Warp compilation can take several minutes.

`simulate` records the centerline, radius profile, root command, no-wall control and test
metrics. It moves the proximal node 10 mm along one axis over 480 steps at 240 Hz. `render`
uses the saved first and final frames, with a cutaway of the near-side basilar wall to show
the tip position. The screenshots are camera-matched. Lighting, materials and preview
geometry are authored in the session layer.

## Recorded checks

The 10 mm base command moved the tip from 1.00 mm outside the inlet plane to 9.00 mm
past it. The straight insertion made no wall projections, and the no-wall control
matched its final tip pose. A separate flat-triangle test verified that nodes with radii
of 0.4 mm and 0.8 mm are projected to clearances of 0.4 mm and 0.8 mm, respectively.
The same test checks that the inlet gate and fixed node remain unaffected.
See `diagnostics/i4h_taper_run.json` for the insertion report.

## Scope

This is a basilar inlet insertion experiment, with containment limited to that vessel and
to points downstream of the inlet plane. Other branches and junctions appear for context.
The radius profile and rod properties are provisional. The experiment does not establish
reachability beyond the inlet or physical Tenzing 7 performance.
