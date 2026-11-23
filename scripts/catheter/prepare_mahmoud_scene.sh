#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
task_image="$HOME/i4h-v071/isaac-lab_2.3.2.sif"
exec env -u LD_PRELOAD apptainer exec "$task_image" bash -c '
  task_usd=(/isaac-sim/extscache/omni.usd.libs-*)
  export PYTHONPATH="${task_usd[0]}"
  export LD_LIBRARY_PATH="${task_usd[0]}/bin"
  exec /isaac-sim/python.sh "$@"
' scene-setup scripts/catheter/prepare_mahmoud_scene.py
