# Reproducible i4h Catheter Simulation Environment

This repository provides an Apptainer-based Python/Slang environment for the i4h catheter simulation workflow.

The container packages the Python dependencies and solver libraries. Patient-specific imaging data, generated meshes, and simulation inputs are provided separately.

IMPORTANT: This is the i4h Python/Slang catheter workflow. It does not install the standalone NVIDIA Isaac Sim application.

## Quick Start (tested on MSI)

> **Authorship note:** This section was written by Claude (Claude Code, an AI assistant) by reconstructing
> the commands from the shell history on Ethan's MSI account after the environment was successfully set up
> on 2026-12-09. The image built this way (`environment/i4h-catheter.sif`) was checked against
> `environment/i4h-python.def` and matches. The history shows commands but not their output, so if a step
> fails for you, check the detailed sections below and the Troubleshooting section.

### What is Apptainer, briefly?

- A **`.sif` file** is a single file containing a whole Linux system with every dependency (CUDA, PyTorch,
  Warp, slangpy, fluorosim, the catheter solver, ...) already installed. You never `pip install` on the cluster.
- The **`.def` file** (`environment/i4h-python.def`) is the recipe used to build that `.sif`.
- `apptainer exec --nv image.sif <command>` runs `<command>` *inside* the image. `--nv` gives it the GPU.
  Your project folder is still visible from inside, so scripts read and write your normal files.

### Steps

Run these on an MSI node with an NVIDIA GPU. For the final interactive viewer you also need a graphical
session (`$DISPLAY` must be set).

```bash
# 1. Clone the project branch (use a path WITHOUT spaces)
git clone -b tarun/milestone-1-and-2-isaacsim git@github.com:DJ-agate/catmapgen.git
cd catmapgen

# 2. Point Apptainer's temporary build space and cache at local scratch.
#    The image is ~11 GB. Building it in your home directory is what failed for us.
#    /scratch.local is per-node, so re-run these lines in every new session before building.
export APPTAINER_TMPDIR=/scratch.local/$USER/apptainer-tmp
export APPTAINER_CACHEDIR=/scratch.local/$USER/apptainer-cache
mkdir -p $APPTAINER_TMPDIR $APPTAINER_CACHEDIR

# 3. Build the container (slow; produces environment/i4h-catheter.sif, which is git-ignored)
bash scripts/setup_environment.sh

# 4. Download just the two TopCoW files needed for case 008.
#    fetch_zip_members.py pulls single files out of the 10.5 GB zip without downloading all of it.
python3 fetch_zip_members.py \
    "https://zenodo.org/records/15692630/files/TopCoW2024_Data_Release.zip?download=1" \
    datasets/topcow/case008 \
    TopCoW2024_Data_Release/imagesTr/topcow_ct_008_0000.nii.gz \
    TopCoW2024_Data_Release/cow_seg_labelsTr/topcow_ct_008.nii.gz

# 5. Convert the CT into simulation inputs (runs inside the container)
apptainer exec --nv environment/i4h-catheter.sif vdt-preprocess-ct \
    --nifti datasets/topcow/case008/topcow_ct_008_0000.nii.gz \
    --output-dir patient_data/case008
# Expect: patient_data/case008/{hu_volume.npy, mu_volume.npy, metadata.json}

# 6. Launch the interactive catheter simulation
bash scripts/run_simulation.sh patient_data/case008/
```

### Notes

- **Skipping the build:** the `.sif` is a normal file. If a teammate already has a working
  `i4h-catheter.sif`, copying it into your `environment/` folder (e.g. via a shared group directory)
  works instead of step 3.
- **`rendering` symlink:** the repo root contains `rendering -> fluorosim/rendering`, which the workflow
  needed to find the renderer. It is committed, so a fresh clone already has it.
- **What did not work:** an earlier attempt that ran a stock `nvidia/cuda` image with a writable
  `--overlay` file was abandoned. Use the `.def` and `scripts/setup_environment.sh` path above instead.

## 1. Software and Hardware Requirements

- Linux workstation or HPC environment.
- NVIDIA GPU.
- NVIDIA GPU driver installed on the host.
- Apptainer installed and configured.
- X11 graphical session for the interactive viewport.
- Git and access to GitHub.
- Sufficient storage for the container image and patient data.

Useful documentation:

- Apptainer installation: https://apptainer.org/docs/user/latest/installation.html
- Apptainer container builds: https://apptainer.org/docs/user/latest/build_a_container.html
- Apptainer NVIDIA GPU support: https://apptainer.org/docs/user/latest/gpu.html

The NVIDIA driver is provided by the host. Apptainer's --nv option exposes GPU devices and relevant host driver libraries inside the container.

## 2. Clone the Repository

```bash
git clone --branch tarun/milestone-1-and-2-isaacsim https://github.com/DJ-agate/catmapgen.git

cd catmapgen
```

The project branch contains the catheter workflow and its associated solver modifications.

## 3. Build the Apptainer Environment

Build the container:

```bash
bash scripts/setup_environment.sh
```

The build uses:

- environment/i4h-python.def
- environment/requirements.txt
- The local catheter-vasculature-solver source directory.

The output image is:

```text
environment/i4h-catheter.sif
```

The image contains the Python environment, PyTorch, Warp, SlangPy, the catheter solver, vasculature digital twin library, and FluoroSim.

The image is not stored in Git because it is a generated binary. Each user builds their own image.

If the build fails because fakeroot is unavailable, check the Apptainer configuration on your HPC system or ask the system administrator about supported unprivileged builds.

## 4. Environment Components

The current environment uses pinned versions for the principal dependencies:

| Component | Version |
|---|---|
| Python | Ubuntu 24.04 system Python |
| PyTorch | 2.5.1 |
| Torchvision | 0.20.1 |
| CUDA wheel variant | cu121 |
| Warp | 1.15.0 |
| SlangPy | 0.43.1 |
| NumPy | 1.26.4 |
| SciPy | 1.15.3 |
| OpenCV | 4.10.0.84 |
| VTK | 9.6.2 |

Additional dependencies are listed in environment/requirements.txt.

The i4h libraries are installed from pinned upstream revisions:

- i4h Tutorials: https://github.com/isaac-for-healthcare/i4h-tutorials
- i4h Sensor Simulation: https://github.com/isaac-for-healthcare/i4h-sensor-simulation

## 5. Patient Data and Anatomy Preparation

Patient-specific data is not included in the repository or container image.

### 5.1 TopCoW Dataset

The project uses the TopCoW cerebral vasculature dataset.

Official dataset:

https://zenodo.org/records/15692630

Users must obtain the dataset according to its license and download instructions.

The relevant data includes:

- CT angiography image.
- Cerebral vessel segmentation.

For Patient 008, the expected source files are:

```text
topcow_ct_008_0000.nii.gz
topcow_ct_008.nii.gz
```

The first file is the CT image and the second is the segmentation.

### 5.2 Vessel Mesh Reconstruction

The repository includes:

```text
scripts/anatomy/reconstruct_vessels.py
```

This script reconstructs vessel surfaces from the segmentation and exports OBJ meshes.

The current script uses the Patient 008 data directory configured in the script. Users should verify the input directory and output directory before running it.

Expected output includes vessel OBJ files and anatomy metadata.

IMPORTANT: OBJ vessel reconstruction is separate from preparation of the simulation CT volume. Generating OBJ meshes alone does not produce all the files required by the interactive catheter workflow.

### 5.3 Simulation Volume Inputs

The current interactive workflow expects a prepared patient-data directory containing at least:

```text
patient_data/
    mu_volume.npy
    metadata.json
    vessel_mask.npy
```

Alternatively, a supported HU volume can be supplied instead of vessel_mask.npy.

The metadata file must contain:

```json
{
  "spacing_zyx_mm": [0.75, 0.5039, 0.5039],
  "origin_xyz_mm": [0.0, 0.0, 0.0]
}
```

These values are an illustrative structure, not universal patient values. Use the actual spacing and origin from the source image.

The volume arrays use ZYX ordering. Metadata spacing uses ZYX ordering, while origin uses XYZ ordering.

Supported vessel mask filenames include:

- vessel_mask.npy
- vessel_segmentation.npy
- segmentation.npy
- mask.npy

Alternatively, supported HU volume filenames include:

- hu_volume.npy
- ct_hu_zyx.npy
- ct_hu.npy

The current reconstruction script exports OBJ meshes but does not generate mu_volume.npy and metadata.json. The conversion and preparation of these simulation inputs must therefore be completed separately before launching the workflow. Do not assume that the OBJ reconstruction step creates them.

## 6. Run the Catheter Simulation

Once the Apptainer image and simulation input directory are available:

```bash
bash scripts/run_simulation.sh /path/to/patient_data
```

The wrapper launches the interactive workflow with:

- NVIDIA GPU access.
- Real vessel collision.
- Straight axial insertion.
- SDF collision mode.

Additional workflow arguments can be passed after the patient-data directory:

```bash
bash scripts/run_simulation.sh /path/to/patient_data --help
```

The host must have a working graphical X11 session for the interactive viewport.

### 6.1 Start the Catheter at the ICA Entry (`--insertion-axis body-axis`)

> **UNTESTED:** This option has not been run in the full interactive viewport or inside the Apptainer container. Check the starting position on screen before relying on any results.

By default, the run script places the catheter in a straight line across the scan, regardless of where the vessel is. The `body-axis` option starts it at the entry of the ICA instead.

1. Convert the CT and vessel segmentation into simulation inputs, using a Python environment with `nibabel` and `numpy`:

```bash
python scripts/data/convert_segmentation.py
```

This uses the simplified right ICA segmentation and CT in `Case_08/` and writes `vessel_mask.npy`, `mu_volume.npy` and `metadata.json` to `patient_data/case008_rica/`. Use `--input`, `--ct` and `--output` for other cases.

2. Launch with the new option:

```bash
bash scripts/run_simulation.sh patient_data/case008_rica \
    --mask-downsample 1 \
    --insertion-axis body-axis
```

`--mask-downsample 1` keeps the thin vessels connected in the contact mesh. The viewport also needs `trimesh`, which it uses to save the contact mesh to `Case_08/`. It is not yet listed in `environment/requirements.txt`, so add it there before building the container.

How the catheter is placed:

- **Tip:** at the lowest (smallest Z) voxel of the vessel skeleton, computed from the full-resolution `vessel_mask.npy` with scikit-image's `skeletonize`.
- **Direction:** straight along +Z, parallel to the long axis of the body.
- **Base:** one catheter length directly below the tip. The length is 65% of the scan width, about 88 mm for case 008, so most of the catheter starts outside the vessel.

Assumptions:

- The scan's Z axis increases toward the head.
- The ICA is the lowest vessel in the mask. If the mask includes other neck vessels, such as the vertebral arteries, the tip may start in the wrong one.
- The ICA runs parallel to the body axis at its entry. In case 008 it is tilted by about 7 degrees.

## 7. Running Manually

The equivalent container command is:

```bash
apptainer exec --nv \
  --bind /path/to/catmapgen:/path/to/catmapgen \
  --bind /path/to/patient_data:/path/to/patient_data \
  environment/i4h-catheter.sif \
  /opt/i4h/venv/bin/python \
  project_workflows/interactive_catheter_slang_viewport.py \
  --ct-dir /path/to/patient_data \
  --vessel-source real \
  --insertion-axis straight \
  --collision-mode sdf
```

Replace the paths with the actual absolute paths on the host.

For interactive execution, the host display and X11 socket/authentication must also be available inside the container. The supplied run script handles the common X11 bind configuration.

## 8. Troubleshooting

### Apptainer Command Not Found

Install Apptainer or load the relevant HPC module:

```bash
module avail apptainer
module load apptainer
```

Module names vary by HPC system.

### NVIDIA GPU Not Detected

Check the host first:

```bash
nvidia-smi
```

Then check from the container:

```bash
apptainer exec --nv environment/i4h-catheter.sif python -c "import torch; print(torch.cuda.is_available())"
```

### Display Is Unavailable

Check:

```bash
echo "$DISPLAY"
```

The interactive viewport requires a graphical session. A headless shell without X11 forwarding will not provide the interactive display.

### Missing Patient-Data Files

Verify that the patient-data directory contains:

- mu_volume.npy
- metadata.json
- A supported vessel mask or HU volume.

### Container Image Missing

Build it again:

```bash
bash scripts/setup_environment.sh
```

## 9. Repository Structure

```text
catmapgen/
    environment/
        i4h-python.def
        requirements.txt
    scripts/
        setup_environment.sh
        run_simulation.sh
        anatomy/
            reconstruct_vessels.py
    project_workflows/
        interactive_catheter_slang_viewport.py
    catheter-vasculature-solver/
    isaac_sim/
    README_ENVIRONMENT.md
```

Generated .sif images, patient datasets, and other large generated artifacts should remain outside Git.

## 10. External References

- TopCoW 2024 dataset: https://zenodo.org/records/15692630
- Apptainer documentation: https://apptainer.org/docs/user/latest/
- NVIDIA CUDA Toolkit: https://developer.nvidia.com/cuda-toolkit
- i4h Tutorials: https://github.com/isaac-for-healthcare/i4h-tutorials
- i4h Sensor Simulation: https://github.com/isaac-for-healthcare/i4h-sensor-simulation
- Project repository: https://github.com/DJ-agate/catmapgen

---

Reproducibility note: The Apptainer definition pins the main Python dependencies and upstream i4h source revisions. For fully bit-for-bit reproducibility, the base image should also be pinned by digest and all transitive Python dependencies should be locked.
