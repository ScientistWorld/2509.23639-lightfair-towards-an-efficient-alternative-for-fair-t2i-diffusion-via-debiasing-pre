#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should call
# scripts/baseline.sh and scripts/method.sh to run baselines and
# the paper's method, each of which calls scripts/evaluate.sh.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
# This is the "gold standard" reproduction — 
# You do not need to run this, but keep this in good shape
# so other agents can easily run a full loop of reproduction and get the paper's numbers.

set -e

cd /home/user

CONFIG="${CONFIG:-data/configs/lightfair_gender_small.json}" \
RUN_DIR="${RUN_DIR:-runs/lightfair_core}" \
EPOCHS="${EPOCHS:-20}" \
BATCH_SIZE="${BATCH_SIZE:-3}" \
IMAGES_PER_PROMPT="${IMAGES_PER_PROMPT:-8}" \
STEPS="${STEPS:-8}" \
HEIGHT="${HEIGHT:-256}" \
WIDTH="${WIDTH:-256}" \
bash scripts/method.sh

python validate.py --compare
