# TopCoW 8 basilar-to-PCA trial

The branch trial uses the basilar artery and the two posterior cerebral arteries.
It recovers the three labels from the original marching-cubes OBJ edge
midpoints and the recorded affine. It verifies the recovered edges along all
three axes, voxel counts, and shared faces against the existing diagnostics.
The union uses the same marching-cubes method as the original mesh export.
The resulting collision surface has a single open basilar inlet and closed
distal ends. The mesh excludes other TopCoW vessels.

## Reproduce on MSI

From the repository root:

```bash
module load python/3.10.9_anaconda2023.03_libmamba
trial_dir="$HOME/projects/catheter-branch-trial"
mkdir -p "$trial_dir/fixed-guide"
python scripts/catheter/audit_topcow8_branch.py \
  --out "$trial_dir/geometry_audit.json" --mesh "$trial_dir/junction.npz"
bash scripts/catheter/i4h_taper_demo.sh branch "$trial_dir"
cp "$trial_dir/junction.npz" "$trial_dir/fixed-guide/"
bash scripts/catheter/i4h_taper_demo.sh branch "$trial_dir/fixed-guide" --fixed-guide
```

The GPU runner uses the same container and pinned i4h tutorial checkout as
the [inlet demo](README_i4h_taper_demo.md). Each trial advances the base by
30 mm over 1,440 steps at 240 Hz from the demo inlet pose. It saves both
wall-enabled and wall-disabled trajectories, along with a JSON report.

## Interpreting the run

A branch entry requires five consecutive branch-labeled tip samples. At each
sample in the sequence the history must stay within 0.10 mm of the 1 mm
rest segment length and within 0.05 mm of wall clearance at evaluated nodes.
The clearance measurement uses the closed joined surface and excludes nodes
within 1 mm above the inlet cap plane and nodes below it. These are exploratory
numerical thresholds. The model has provisional mechanics, and the clearance
check samples rod nodes.

With the original fixed guide, the wall-disabled rod stretches by about
15 mm after a nominally advancing node reaches the end of the guide. The
releasing-guide variant reads the current root position during GPU projection
and releases nodes as their nominal arc-length position passes the guide
exit. This removes the large guide-induced stretch in the wall-disabled
control. With wall contact, the releasing-guide trial still exceeds the
segment-length threshold after approximately 12.77 mm of commanded travel.
The tip later samples the left PCA, but neither branch meets the entry
criterion. The result leaves reachability unresolved for both branches.

See the [geometry audit](../../diagnostics/topcow8_branch_audit.json),
[releasing-guide report](../../diagnostics/topcow8_branch_trial.json), and
[fixed-guide report](../../diagnostics/topcow8_branch_fixed_guide.json).
