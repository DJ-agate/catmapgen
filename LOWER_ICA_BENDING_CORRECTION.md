# Lower right ICA bending correction

## What changed

The original lower right ICA run developed a near-180° hairpin and measurable shaft overlap. The existing vessel and segment-length checks did not measure self-contact. The experimental solver adds a local three-node bend projection and radius-based repulsion for nonadjacent shaft nodes. Both are applied during the existing constraint iterations. The bend projection is approximate and has not been calibrated to the Tenzing 7. The overlap metric samples nodes and cannot rule out contact between segments.

The MSI runs used the original lower ICA inlet and Case 8 geometry, with the baseline catheter setup and a commanded 100 mm axial push. The original 64-iteration run and corrected 64-iteration run used the same solver iteration budget. A second corrected run used 128 iterations.

## Results

| Run | Base push through last valid frame (mm) | Largest joint bend in valid frames | Largest measured node overlap in valid frames (mm) |
|---|---:|---:|---:|
| Original, 64 iterations | 100.00 | ~180° | 1.575 |
| Corrected, 64 iterations | 54.13 | 49.61° | 0.000 |
| Corrected, 128 iterations | 93.46 | 53.46° | 0.018 |

Validity in this table refers to the original vessel and segment-length checks. The original run passed those checks even with the hairpin. The equal-iteration comparison shows that the correction suppressed the fold and overlap, while the corrected run needed more iterations to maintain segment-length tolerance over a longer push.

At a matched 45 mm base push, the tip advanced 28.24 mm in the original **16-iteration** run, 31.54 mm in the corrected 64-iteration run, and 32.64 mm in the corrected 128-iteration run. The 4.40 mm difference combines the correction with a higher iteration budget. It cannot be attributed to the correction alone.

At 93.50 mm of push, the corrected 128-iteration run first exceeded the 0.10 mm segment-length tolerance, with 0.123 mm of segment error. The tip remained in the ICA and did not enter M1. The closest measured distance to an M1 voxel center was about 28.6 mm during that run.

## Reproducibility and replay

- Corrected jobs on MSI were 9816746 (64 iterations) and 9816760 (128 iterations). The experimental code is in the corrected job's `study/scripts/catheter/run_ica.py` copy. The branch includes the [exact tested patch](scripts/catheter/lower_ica_bending.patch). Apply it in a separate worktree to preserve the baseline solver for comparison.
- The side-by-side replay uses the original 64-iteration run on the left and the corrected 128-iteration run on the right. Both begin at the original inlet. The corrected catheter holds at its last valid frame.
- [Frame-by-frame audit CSVs on MSI](https://ondemand.msi.umn.edu/pun/sys/dashboard/files/fs//users/2/attaa002/catheter-ica-rerun/job-9784887-1GIsAf/native)
- [Corrected run manifest, trajectory, and summary on MSI](https://ondemand.msi.umn.edu/pun/sys/dashboard/files/fs//users/2/attaa002/catheter-ica-rerun/job-9784887-1GIsAf/bend128-9816760/corrected)
- [Browser replay](https://ondemand.msi.umn.edu/pun/sys/dashboard/files/fs//users/2/attaa002/catheter-ica-rerun/job-9784887-1GIsAf/bend128-9816760/corrected/lower_ica_bending_comparison.gif)
- [Isaac Sim scene](https://ondemand.msi.umn.edu/pun/sys/dashboard/files/fs//users/2/attaa002/catheter-ica-rerun/job-9784887-1GIsAf/bend128-9816760/corrected/lower_ica_bending_comparison.usdc?download=1)

## Reapply the experiment

From the repository root in an isolated worktree, use the same study dependencies and original lower-inlet `ica1.npz` input recorded in the MSI manifest.

```bash
git apply --check scripts/catheter/lower_ica_bending.patch
git apply scripts/catheter/lower_ica_bending.patch
export PYTHONPATH="$PWD/catheter-vasculature-solver/src${PYTHONPATH:+:$PYTHONPATH}"
python scripts/catheter/run_ica.py /path/to/ica1.npz out/bending-128 --pilot --advance 100 --iterations 128
```

The patched `run_ica.py` SHA-256 matches the MSI run manifest (`a49e8b97b839a61a7eecb0d38aa97b30ea28637dcf6c6726b784475098efea5e`).
