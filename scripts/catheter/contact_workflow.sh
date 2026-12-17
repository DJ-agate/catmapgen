#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
task_root="$PWD"
task_image="$HOME/i4h-v071/isaac-lab_2.3.2.sif"
case "${1:-build}" in
  build)
    exec env -u LD_PRELOAD apptainer exec "$task_image" bash -c 'task_usd=(/isaac-sim/extscache/omni.usd.libs-*); export PYTHONPATH="${task_usd[0]}" LD_LIBRARY_PATH="${task_usd[0]}/bin"; exec /isaac-sim/python.sh "$@"' contact-build scripts/catheter/build_contact_scene.py
    ;;
  test)
    exec env -u LD_PRELOAD apptainer exec --nv --env LD_PRELOAD= "$task_image" /isaac-sim/python.sh scripts/catheter/test_contact_scene.py
    ;;
  preview)
    exec env -u LD_PRELOAD apptainer exec --nv --writable-tmpfs --bind /tmp/.X11-unix:/tmp/.X11-unix --env DISPLAY="$DISPLAY" --env ACCEPT_EULA=Y --env LD_PRELOAD= --pwd /isaac-sim "$task_image" bash ./runapp.sh --exec "$task_root/scripts/catheter/preview_contact_scene.py"
    ;;
  *) printf "Usage: bash %s {build|test|preview}\n" "$0" >&2; exit 2 ;;
esac
