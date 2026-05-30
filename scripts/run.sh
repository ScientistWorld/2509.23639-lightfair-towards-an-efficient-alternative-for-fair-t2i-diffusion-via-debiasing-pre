#!/bin/bash
# Job script: score the visible train and held-out test evaluation slices
# against the frozen selected LightFair run.

set -euo pipefail

cd /home/user

RUN_DIR="runs/lightfair_core_afe_tau_025"

bash scripts/evaluate_train.sh "$RUN_DIR"
bash scripts/evaluate_test.sh "$RUN_DIR"
