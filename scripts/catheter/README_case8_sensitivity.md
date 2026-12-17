# Case 008 catheter sensitivity study

The primary comparison uses the basilar inlet and both posterior cerebral arteries (PCAs) in TopCoW Case 008. It tests one starting pose. No internal centerline or target attracts the tip. The catheter is an approximate tapered rod. Do not interpret a branch observation as clinical access or extrapolate to the updated ICA.

## Results

See [the nine settings](case8_comparison.csv). All nine first met the left PCA label criterion at **15.08333 mm of commanded base travel**. No right PCA window was observed. Eight passed the length and sampled wall checks for the full 30 mm. The reference repeat reproduced the tip trace exactly. With the vessel disabled, the straight control first violated the wall envelope at 11.29167 mm. No control counts as a reachable branch.

| Check | Max segment error (mm) | Worst sampled overlap (mm) | Interpretation |
|---|---:|---:|---|
| Reference, 100 mm rod, 64 iterations | 0.04523 | 0.01841 | Passed |
| Same settings, node contact only | 0.10140 | 0.15871 | Failed at 13.1875 mm, before branch entry |
| Bend 0.05, damping 0.05, 64 iterations | 0.15017 | 0.02257 | Length failure at 28.5625 mm |
| Same setting, 128 iterations | 0.03834 | 0.03240 | Passed separately, original failure retained |
| Reference settings, 300 mm rod | 0.03009 | 0.01893 | Passed, same first left PCA window |

Among passing settings, bend 0.10 with zero wall damping deviated most from the reference, peaking at 0.718 mm and ending 0.646 mm away. Compare at equal base travel. This difference describes sensitivity, not accuracy. The sensitivity to iteration count warrants a convergence study before treating a small parameter effect as physical.

## Model and checks

- The team solver comes from [a18a86a](https://github.com/DJ-agate/catmapgen/commit/a18a86a29291aa8d19cf4e6feecf2458439e0008). We reuse the inlet, geometry and projection helpers from 97c6ae6. The standalone workflow runs in Isaac Sim 5.1 Python on an MSI A40. Isaac Sim plays the recorded positions.
- The rod starts 1 mm outside the inlet. Each of its 100 edges is 1 mm long. Radius decreases smoothly from 0.7874 to 0.3937 mm over the last 20 mm. The bend and twist multipliers taper to 25% and 50% of their proximal values. Young's modulus is fixed at the team's provisional 1 MPa viewport default. The longer pilot changes the number of edges to 300. Neither uses the proposed full graded modulus model.
- Drive the root 30 mm at 5 mm/s over 1,440 steps at 240 Hz. External guide constraints release at the inlet. Vary the proximal bend multiplier (0.05, 0.10, 0.20) and tangential velocity loss (0, 0.05, 0.10). Reference values are 0.10 and 0.05. Loss tapers across a 0.05 mm wall band and is applied after velocity integration. It is a time-step-dependent proxy for drag, not a measured Coulomb coefficient.
- Alternate guide, segment length and tapered contact constraints 64 times per step. Every fourth iteration also corrects three points along each edge. Check nodes and seven interior samples per edge on a closed validation surface, excluding the first 1 mm above its inferior cap. Reject length errors above 0.10 mm or sampled overlap above 0.05 mm. These tests cannot prove continuous clearance.
- A window needs five consecutive tip labels before a failure. CSV entry distances record the start of that window. A blank means no qualifying window. The full-run column is stricter about later failures. The raw node check uses surface normals and the interior check uses ray parity. The audit resolves disagreements via solid angles. For example, the raw b05_d00 node flag at 29.6875 mm cleared this independent check. Original flags remain in summary.csv.
- The first exploratory series used node-only projection, 128 iterations, and three extra samples for diagnosis. Use the matched 64-iteration node-only control above for the comparison. The group still needs a common ICA pose, shared mechanical assumptions, and matched World Model output for the two-map comparison.

## Reproduce on MSI

Start from a fresh checkout of this branch. Run at the repository root with a GPU allocation. The launcher uses the existing Isaac Lab container. Set ISAAC_CONTAINER when it is elsewhere. The solver is pinned separately to avoid duplicating its package or changing another branch.

```bash
set -eo pipefail
git fetch origin ethan/positioning-catheter
solver=a18a86a29291aa8d19cf4e6feecf2458439e0008
test ! -e catheter-vasculature-solver
git archive "$solver" catheter-vasculature-solver/src | tar -x
module load python/3.10.9_anaconda2023.03_libmamba
work=$(mktemp -d "$HOME/projects/case8.XXXXXXXX")
mesh="$work/junction.npz"
out="$work/grid"
python scripts/catheter/audit_topcow8_branch.py --out "$work/geometry.json" --mesh "$mesh"
run_case8() { bash scripts/catheter/sweep_python.sh "scripts/catheter/$1" "${@:2}"; }
run_case8 run_sensitivity.py --mesh "$mesh" --out "$out"
run_case8 audit_contact_sign.py "$out" "$mesh"
run_case8 plot_sensitivity.py "$out"
run_case8 export_sweep_replay.py "$out" "$mesh"
```

Each new experiment needs an unused output folder. The main run writes a manifest with input hashes, summary.csv and every rod frame in NPZ files. The audit adds sign_audit.csv. Plotting checks the controls and creates comparison.csv, axial_progress.png and tip_separation.png. The USD replay contains 181 poses over six seconds. For interactive viewing, open reference_replay.usdc in Isaac Sim and select Case8Camera.

### Additional trials

```bash
run_case8 run_sensitivity.py --mesh "$mesh" --out "$work/nodes" --pilot --node-only
run_case8 run_sensitivity.py --mesh "$mesh" --out "$work/long" --pilot --length-mm 300
# Run the flagged pair separately. Keep the main study untouched.
sed '/^    if not args.pilot:/i\    if args.pilot:\n        cases = [("reference", 0.05, 0.05, True)]' \
    scripts/catheter/run_sensitivity.py > "$work/check_b05_d05.py"
# Use a temporary script in the original package to preserve ROOT resolution.
trial_script=$(mktemp scripts/catheter/refine_XXXXXXXX.py)
cp "$work/check_b05_d05.py" "$trial_script"
bash scripts/catheter/sweep_python.sh "$trial_script" --mesh "$mesh" --out "$work/refine" --pilot --iterations 128
for folder in "$work/nodes" "$work/long" "$work/refine"; do
    run_case8 audit_contact_sign.py "$folder" "$mesh"
done
```

### Fixed-camera exports

Run this from a graphical MSI desktop with DISPLAY set. It opens the replay, verifies the times at 0, 3 and 6 seconds, saves three PNGs and closes the application.

```bash
env -u LD_PRELOAD apptainer exec --nv --writable-tmpfs \
    --bind /tmp/.X11-unix:/tmp/.X11-unix --env DISPLAY="$DISPLAY" --env LD_PRELOAD= \
    "${ISAAC_CONTAINER:-$HOME/i4h-v071/isaac-lab_2.3.2.sif}" /isaac-sim/python.sh -u \
    scripts/catheter/capture_sweep.py "$out/reference_replay.usdc"
```
