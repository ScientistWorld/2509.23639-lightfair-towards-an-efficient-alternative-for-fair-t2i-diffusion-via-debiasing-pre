#!/bin/bash
# Reproduce the paper's result end to end: train LightFair at the paper's
# settings into runs/lightfair, then score it (and the built-in SD baseline)
# on the visible and hidden splits.
#
# Assumes the container is built and scripts/download.sh has been run.
set -e
cd /home/user

bash scripts/method.sh            # train + scoring/scores_train.json
bash scripts/evaluate_test.sh     # scoring/scores_test.json
python validate.py --compare
