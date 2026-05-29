#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

CONFIG=data/configs/lightfair_gender_small.json \
RUN_DIR=runs/lightfair_core_afe_fuller \
EPOCHS=160 \
BATCH_SIZE=16 \
IMAGES_PER_PROMPT=24 \
STEPS=12 \
HEIGHT=256 \
WIDTH=256 \
LAMBDA_Q=1.0 \
LAMBDA_REG=0.1 \
TAU_FRACTION=0.75 \
bash scripts/method.sh

python validate.py --compare
