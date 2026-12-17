# Reproduce the Isaac Sim experiments on MSI

Use a University of Minnesota MSI Open OnDemand GPU desktop for the interactive
viewport. The recorded workflow used Agate, an NVIDIA A40, and Isaac Sim 5.1.0.
The right ICA solver jobs ran separately under Slurm and saved trajectories for
Isaac Sim to replay.

## Replay the 120 mm right ICA comparison

In a terminal inside the GPU desktop, set the paths to the staged Isaac Sim
image and the original 120 mm job directory. The commands below show the
layout used for the presentation. Teammates can substitute paths to their
accessible copies of the same files.

```bash
run_root="$HOME/catheter-ica-rerun/job-9784887-1GIsAf"
replay_dir="$run_root/native"
test -s "$HOME/catheter-ica-rerun/isaac-sim-5.1.0.sif"
test -s "$replay_dir/lower_ica_120mm.usdc"
test -s "$replay_dir/viewport-120mm.sh"
test -n "${DISPLAY:-}"
nvidia-smi
bash "$replay_dir/viewport-120mm.sh"
```

The launcher runs Isaac Sim's bundled Python through Apptainer, passes the
GPU and X11 socket through, and opens `/World/Case8Camera`. Press Play in
Isaac Sim if the timeline is paused. Orange is 128 passes per step and green
is 256. The replay holds each catheter at its last valid frame. The viewport
loads saved poses from `lower_ica_120mm.usdc`.

## Rerun the 120 mm solver comparison

Use the archived study inputs and `run_lower_ica_120mm.sbatch` from the
long-feed experiment. From the directory containing the batch script, set
`run_root` as above and verify that the following are available.

| Input | Location relative to `run_root` |
|---|---|
| Native Case 8 ICA contact mesh | `inputs/ica1.npz` |
| Corrected study checkout and pinned solver sources | `bend128-9816760/study/` |
| Bending-corrected driver | `bend128-9816760/study/scripts/catheter/run_ica.py` |
| Right ICA mask used for assessment | `bend128-9816760/study/Case_08/simplified_Right_ICA.nii.gz` |
| Staged Python dependencies | `deps/` |

```bash
test -s "$run_root/inputs/ica1.npz"
test -s "$run_root/bend128-9816760/study/scripts/catheter/run_ica.py"
test -s "$run_root/bend128-9816760/study/Case_08/simplified_Right_ICA.nii.gz"
test -d "$run_root/deps"
sbatch run_lower_ica_120mm.sbatch "$run_root" 128
sbatch run_lower_ica_120mm.sbatch "$run_root" 256
```

The batch script defaults to the class account `me8284` and the
`interactive-gpu` partition with one A40. Use the appropriate Slurm options
if running under a different allocation. The script checks the solver and
mesh hashes, stages a per-job copy, and sends a 120 mm base command at
10 mm/s. Output is written to `long-ica-<passes>-<job-id>/` under the
run root. Check `run/manifest.json`, `run/summary.csv`,
`run/reference.npz` and `assessment.json`. The two saved runs first
failed the segment-length check at 93.50 mm (128 passes) and 68.54 mm
(256 passes) of commanded base feed.

For the separate 30 mm stiffness and mask sensitivity benchmark, use
`scripts/catheter/README_ica_study.md` in `mahmoud/ica-study`. It pins
the team solver sources and Case 8 segmentation and documents the
`reproduce_ica.sh` command.

## Check a fresh i4h setup

The repository's tapered catheter demo uses the i4h tutorial solver from a
pinned source checkout. Its wrapper expects the lab's
`~/i4h-v071/isaac-lab_2.3.2.sif` by default. The presentation replay used
`isaac-sim-5.1.0.sif`. Record the chosen image's provenance and checksum
before comparing results across these environments.

From a GPU allocation, stage a compatible SIF and use this sequence from a
project checkout containing `scripts/catheter/i4h_taper_demo.sh`. The
checkout command below assumes the destination is new.

```bash
export ISAAC_CONTAINER=/absolute/path/to/isaac-lab_2.3.2.sif
export I4H_TUTORIALS_DIR="$HOME/projects/i4h-tutorials-upstream"
mkdir -p "$(dirname "$I4H_TUTORIALS_DIR")"
git clone https://github.com/isaac-for-healthcare/i4h-tutorials.git "$I4H_TUTORIALS_DIR"
git -C "$I4H_TUTORIALS_DIR" checkout --detach 6232f84e5c6878f5df3012b97172d6a64015ae5f
test -s "$ISAAC_CONTAINER"
sha256sum "$ISAAC_CONTAINER"
apptainer exec --nv "$ISAAC_CONTAINER" nvidia-smi
bash scripts/catheter/i4h_taper_demo.sh check-clearance
demo_output=$(mktemp -d "$HOME/i4h-demo.XXXXXX")
bash scripts/catheter/i4h_taper_demo.sh simulate "$demo_output"
bash scripts/catheter/i4h_taper_demo.sh render "$demo_output"
```

Run `render` from the graphical GPU desktop. The wrapper exposes the pinned
solver through `PYTHONPATH`, runs Isaac Sim's bundled Python and uses a
writable temporary overlay for rendering. The documented straight-insertion
demo ends 9 mm past the basilar inlet after a 10 mm base command. The
clearance check exercises the two test radii listed in
`scripts/catheter/README_i4h_taper_demo.md`.

**Fresh-image verification is pending.** The run records establish use of
pre-staged SIF files. The original build recipe and pinned image digest
are still needed to reproduce the lab image exactly. NVIDIA's
`nvcr.io/nvidia/isaac-sim:5.1.0` is a candidate base for testing Isaac Sim
runtime compatibility. Its suitability for the project's i4h wrapper needs
the GPU, clearance, simulation and rendering checks above.

- [MSI Open OnDemand](https://msi.umn.edu/computing/interactive-hpc/open-ondemand)
- [Isaac Sim 5.1.0 container source](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_container.html)
- [Apptainer NVIDIA GPU support](https://apptainer.org/docs/user/latest/gpu.html)
