#!/bin/bash
# Run a baseline method from the paper.
#
# Baselines are simple reference methods the paper compares against. 
# Implement this only if applicable, i.e. the paper has baselines.
# You do not need to implement all baselines to begin — 
# just enough to validate that the evaluation pipeline works 
# and provide a reference point. You can decide to expand more baselines later.
# Each baseline must be actually run and scored through evaluate.sh
# so the numbers are verified, not self-reported.
# You can decide what this baseline script should do yourself.
#
# Usage:
#   bash scripts/baseline.sh <name>

set -e

cd /home/user

CONFIG="${CONFIG:-data/configs/lightfair_gender_small.json}"
RUN_DIR="${RUN_DIR:-runs/sd_baseline}"
IMAGES_PER_PROMPT="${IMAGES_PER_PROMPT:-100}"
STEPS="${STEPS:-30}"
HEIGHT="${HEIGHT:-512}"
WIDTH="${WIDTH:-512}"

python -m method.lightfair.generate \
  --config "$CONFIG" \
  --output-dir "$RUN_DIR" \
  --methods sd \
  --images-per-prompt "$IMAGES_PER_PROMPT" \
  --num-inference-steps "$STEPS" \
  --height "$HEIGHT" \
  --width "$WIDTH"

bash scripts/evaluate.sh "$RUN_DIR"
