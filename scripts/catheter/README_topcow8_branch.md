# TopCoW 8 basilar-to-PCA trial

This trial advances the tapered rod from the basilar artery inlet toward the
left and right posterior cerebral arteries (PCAs). The geometry audit
recovers and checks the three voxel labels from the original marching-cubes
surfaces and voxel-to-world affine. Their union forms one collision surface
with an open basilar inlet and closed distal ends. The mesh excludes the other
TopCoW vessels.

## Reproduce on MSI

From the repository root, build the collision mesh and run the trial with the
same container and pinned i4h checkout as the [inlet demo](README_i4h_taper_demo.md).

```bash
module load python/3.10.9_anaconda2023.03_libmamba
trial_dir="$HOME/projects/catheter-branch-checkpoint"
mkdir -p "$trial_dir"
python scripts/catheter/audit_topcow8_branch.py \
  --out "$trial_dir/geometry_audit.json" --mesh "$trial_dir/junction.npz"
bash scripts/catheter/i4h_taper_demo.sh branch "$trial_dir"
```

The runner advances the base by 30 mm over 1,440 steps at 240 Hz using the
inlet demo's initial pose. It saves a JSON report and separate wall-enabled
and wall-disabled trajectories. For a sweep comparison, use a distinct output
directory containing a copy of `junction.npz` for each run. Pass
`--contact-length-iterations 16`, `64`, or `0` after the output directory.
Zero reproduces the original wall-only projection. Use
`--fixed-guide --contact-length-iterations 0` to reproduce the fixed-guide
baseline, which created artificial stretch even with walls disabled.

## How the solver works

The i4h solver first advances the rod and enforces its internal constraints.
Moving each node away from the wall afterward can change the distance between
neighboring nodes. The branch solver now repeats three operations within
each time step.

1. Guide the proximal nodes along the insertion axis.
2. Restore each segment toward its 1 mm rest length. Separate even and odd
   edges so simultaneous GPU threads update disjoint pairs. Split each
   correction by inverse mass so the fixed anchor stays in place.
3. Project nodes inside the collision surface using each node's tapered radius.
   Wall projection finishes each sweep, so the report measures both residual
   wall clearance and segment length after that final projection.

The branch CLI defaults to 128 sweeps, the smallest count tested here that
passed on the full trajectory. Clearance is measured with the closed joined
surface at sampled rod nodes more than 1 mm from the inlet cap plane on the
vessel side. A branch entry requires five consecutive tip samples with that
voxel label and no prior segment-length error over 0.10 mm or clearance
shortfall over 0.05 mm. The recorded entry distance is the command value of
the first sample in that window.

## Results for this inlet pose and axial command

| Sweeps | Max segment-length error (mm) | First tolerance violation at push (mm) | Valid left PCA samples |
| --- | ---: | ---: | ---: |
| 0 | 6.196 | 12.771 | 0 |
| 16 | 0.249 | 20.083 | 240 |
| 64 | 0.136 | 27.333 | 588 |
| 128 | 0.00621 | None over 30 mm | 717 |

With 128 sweeps the left PCA entry window starts at 15.083 mm and the tip
finishes in the left PCA. All evaluated frames pass the existing numerical
tolerances. The wall-disabled control enters neither branch. The right PCA
is unobserved under this specific command and pose. The model uses
provisional catheter mechanics and the wall check samples nodes, so these
observations are scoped to this simulation and trajectory.

- [Geometry audit](../../diagnostics/topcow8_branch_audit.json)
- [128-sweep report](../../diagnostics/topcow8_branch_coupled.json)
- [Sweep comparison](../../diagnostics/topcow8_branch_contact_sweep.json)
- [Original wall-only report](../../diagnostics/topcow8_branch_trial.json)
- [Fixed-guide report](../../diagnostics/topcow8_branch_fixed_guide.json)
