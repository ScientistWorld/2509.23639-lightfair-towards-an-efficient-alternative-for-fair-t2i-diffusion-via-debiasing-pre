#!/bin/bash
# Job script: reproduce the reference end to end.
# Trains LightFair at the paper's settings into runs/lightfair (two-stage
# switch tau = 0.9 T), scores it and the built-in SD baseline on the visible
# split (scoring/scores_train.json) and on the hidden split
# (scoring/scores_test.json), then compares with scoring/reference.json.
# Request 2 GPUs: the two attribute batches of each training step are generated
# in parallel (identical results to one GPU).
set -euo pipefail
cd /home/user
if [ -z "${DEVICES:-}" ] && command -v nvidia-smi >/dev/null 2>&1; then
  if [ "$(nvidia-smi -L 2>/dev/null | wc -l)" -ge 2 ]; then
    export DEVICES="$(python scripts/pick_gpus.py | awk '{printf "cuda:%s,cuda:%s", $1, $2}')"
  fi
fi
bash scripts/reproduce.sh
# Once you set action to 'submit' or 'done', STOP immediately.
