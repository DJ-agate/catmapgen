# Case 8 right ICA study

Mahmoud Alhihi · 12 December 2026 · ME 8284

**30 mm of base feed produced 23.303 mm of axial depth on the native mask and 23.271 mm at stride 2.** The final tip positions differ by 1.877 mm in 3D. Use RAS coordinates and the full trajectory for a World Model comparison. These are numerical experiments on one trajectory. A reachability map requires additional target definitions and matched World Model runs.

## Reproduce on MSI

Use a fresh checkout of `mahmoud/ica-study` on an MSI GPU desktop. The pinned solver is the same seven-file package used in the earlier sensitivity work. Fetch only the input and solver from the team history. Never extract over local modifications.

```bash
set -eo pipefail
git fetch origin ethan/positioning-catheter
test ! -e Case_08 && test ! -e catheter-vasculature-solver
git archive 0d6a77e3027ff842ead113d272fd40a909fa5a6f Case_08/simplified_Right_ICA.nii.gz | tar -x
git archive a18a86a29291aa8d19cf4e6feecf2458439e0008 catheter-vasculature-solver/src | tar -x
module load python/3.10.9_anaconda2023.03_libmamba
deps=$(mktemp -d)
python -m pip install --no-deps --target "$deps" nibabel==5.2.1
export PYTHONPATH="$deps${PYTHONPATH:+:$PYTHONPATH}"
bash scripts/catheter/reproduce_ica.sh "$HOME/projects/ica-$(date +%s)" --capture
```

Omit `--capture` without a graphical display. The runner expects the lab's Isaac Sim 5.1 Apptainer image under `~/i4h-v071/isaac-lab_2.3.2.sif` or `ISAAC_CONTAINER`. Warp 1.11 ran the study on an NVIDIA A40. Allow space for the Kit cache. The solver uses a read-only image while RTX needs a writable temporary overlay. Check all three output images even when Kit returns exit status zero.

## What is being tested

- The mask is Ethan's simplified right ICA, labels 4, 5, 11, 13, 17, 18 and 35. Convert to canonical RAS. Threshold all positive labels, take every first or second voxel, then extract the 0.5 surface. Native spacing is 0.50390625 × 0.50390625 × 0.75 mm. The interactive viewport clamps the real-mask collision stride to 1 or 2.
- Both runs start at the centroid of the first label-35 slice, RAS (14.92153, 157.28791, −240.70001) mm. The tip begins 1 mm inferior to that plane. Drive along superior (+Z) at 10 mm/s for 3 s. This centroid is a reproducible pose choice. Check it against the IWM pose before comparison.
- The contact surface is closed below the inlet with four replicated slices for robust signs. Only points above the plane receive wall contact. The visible surface omits the extension and has 36,616 or 8,830 triangles. The display crops the inlet region without modifying dynamics.
- The 300 one-millimetre edges follow Ethan's December 8 design. Diameter ramps from 0.787 to 1.575 mm over the distal 20 mm. The solid tip has E = 18 MPa, G = 6.43 MPa. Shaft values increase linearly to 500 and 178.6 MPa. The physical descriptors are EI and GJ with I = πr⁴/4 and J = 2I. The i4h profiles use ratios to the solid full-diameter section at the tip modulus, anchored at 0.1. This preserves relative variation in the regularized solver. Absolute bending stiffness and wall friction remain uncalibrated.
- Unreleased nodes track the commanded axial feed rigidly during projection. Nodes release by paid-out length without a centerline target. The contact projection caps tangential slip removal at μ times the normal correction. Edge interiors receive extra clearance projections. Walls are rigid, gravity is zero, dt is 1/240 s and there are 16 projection sweeps.
- A 0.10 mm per-step prediction bound limits numerical jumps before projection. It does not prescribe the final position. `limited` counts node interventions. `max_step_mm` measures the largest finished node step. `max_correction_mm` measures an internal node correction and is distinct from the residual overlap.

## Results and checks

[25 measured rows](ica_results.csv) include 2 masks × 3 bend multipliers (0.5, 1, 2) × 3 friction values (0, 0.05, 0.10), two repeats, two no-wall controls and three additional native diagnostics. The reference uses 1× and μ = 0.05. Depth is superior displacement from the inlet plane. It differs from arc length, base feed and 3D distance.

| Metric | Native | Stride 2 |
|---|---:|---:|
| Reference depth (mm) | 23.303 | 23.271 |
| Depth range across grid (mm) | 23.288–23.303 | 23.081–23.271 |
| Reference gain over last 5 mm (mm) | 1.280 | 0.988 |
| Maximum sampled overlap across grid (mm) | 0.0177 or less | 0.0189 or less |
| Maximum length error across grid (mm) | 0.0089 or less | 0.0075 or less |
| Last passing no-wall feed (mm) | 15.500 | 16.625 |

Every main trial passed the geometric screen. Both reference repeats matched at recorded precision. At each of 721 frames the audit samples eight points per edge on the inserted portion using a closed-mesh ray query. Fail the prefix permanently for overlap above 0.05 mm, length error above 0.10 mm, released-node escape or upstream drift above 0.001 mm. The tolerances are engineering choices and the checks share the simulation mesh. They cannot establish continuous containment or clinical performance.

**Numerical sensitivity matters.** Removing the limiter gave 23.118 mm depth with a 1.231 mm maximum node step. Doubling it gave 23.351 mm. Doubling iterations at the default bound gave 23.293 mm. The unbounded jump and the resulting depth spread are reasons to avoid ranking materials from these differences. Native reference drift was 0.000032 mm or less. The reference tip kept moving, although the last 5 mm of push produced less axial gain. An earlier exploratory run used a different query and sweep count and is excluded.

## Replay and handoff

Open `ica-comparison.usdc` in Isaac Sim, select `/World/Case8Camera` and play 0–3 s. Left to right are native μ = 0 (gold), native μ = 0.05 (orange), and stride 2 μ = 0.05 (green), all 1×. Each has 91 recorded poses checked against the original frame positions. Only the distal 48 nodes are displayed. The panels are translated in the viewer, so use the raw trajectory for quantitative work.

The run folders contain a manifest with input and solver hashes, summary CSV, and one NPZ per run. Use `command_mm`, `tip_ras_mm`, `valid`, `segment_error_mm` and `wall_gap_mm` for comparison. `frames` are local metres. Convert using `frames @ basis.T + pose_origin_m`. A missing wall gap before entry is expected. A valid prefix ends at `valid_to_mm`. For IWM, match anatomy, start, drive and coordinates before scoring common targets. No clinical reachability or cross-platform agreement is claimed.
