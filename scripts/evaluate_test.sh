#!/bin/bash
# Held-out test-slice evaluator for the LightFair gym.
#
# Mirrors scripts/evaluate.sh: pass the same run directory used for the train
# slice. Writes scoring/scores_test.json and scores the methods that appeared
# in scoring/scores_train.json.

set -e

cd /home/user

mkdir -p scoring

RUN_DIR="${1:-runs/lightfair}"
python -m eval.test.evaluate \
  --run-dir "$RUN_DIR" \
  --scores-path scoring/scores_test.json \
  --required-methods-from scoring/scores_train.json
