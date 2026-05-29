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

CONFIG=data/configs/lightfair_gender_smoke.json \
RUN_DIR=runs/lightfair_smoke \
EPOCHS=1 \
BATCH_SIZE=1 \
IMAGES_PER_PROMPT=1 \
STEPS=2 \
HEIGHT=256 \
WIDTH=256 \
bash scripts/method.sh
