#!/bin/bash

set -euo pipefail

mkdir -p checkpoints
cd checkpoints

download_file () {
  local url="$1"
  local out_name="$2"
  if [[ -z "${url}" ]]; then
    echo "skip ${out_name}: URL is empty"
    return 0
  fi
  gdown "${url}" -O "${out_name}"
}

# Optional environment variables:
#   PERCEPTION_CKPT_URL
#   DYNAMICS_CKPT_URL
download_file "${PERCEPTION_CKPT_URL:-}" "perception_best.pth"
download_file "${DYNAMICS_CKPT_URL:-}" "dynamics_best.pth"

echo "Model download script finished."
