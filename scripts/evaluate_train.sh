#!/bin/bash
# Visible train-slice evaluator for the LightFair gym.
#
# Mirrors scripts/evaluate.sh: pass a run directory containing generated.jsonl.
# Writes scoring/scores_train.json for development-time scoring.

set -e

cd /home/user

mkdir -p scoring

RUN_DIR="${1:-runs/lightfair}"
python -m eval.train.evaluate --run-dir "$RUN_DIR" --scores-path scoring/scores_train.json
