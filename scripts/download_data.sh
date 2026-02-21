#!/bin/bash

set -euo pipefail

mkdir -p data/perception_data data/dynamics_data
cd data

download_zip () {
  local url="$1"
  local out_name="$2"
  local target_dir="$3"
  if [[ -z "${url}" ]]; then
    echo "skip ${target_dir}: URL is empty"
    return 0
  fi
  if [[ ! -f "${out_name}" ]]; then
    gdown "${url}" -O "${out_name}"
  fi
  unzip -o "${out_name}" -d "${target_dir}"
  rm -f "${out_name}"
}

# Optional environment variables:
#   PERCEPTION_DATA_URL
#   DYNAMICS_DATA_URL
download_zip "${PERCEPTION_DATA_URL:-}" "perception_data.zip" "perception_data"
download_zip "${DYNAMICS_DATA_URL:-}" "dynamics_data.zip" "dynamics_data"

echo "Data download script finished."
