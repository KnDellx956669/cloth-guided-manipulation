#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-all}"

case "${MODE}" in
  perception)
    python -m train.train_perception
    ;;
  dynamics)
    python -m train.train_dynamics
    ;;
  all)
    python -m train.train_perception
    python -m train.train_dynamics
    ;;
  *)
    echo "Usage: bash run_train.sh [perception|dynamics|all]"
    exit 1
    ;;
esac
