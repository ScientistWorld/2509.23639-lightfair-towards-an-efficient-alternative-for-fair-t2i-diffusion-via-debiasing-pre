#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

CONFIG="${CONFIG:-data/configs/lightfair_gender_small.json}"
RUN_DIR="${RUN_DIR:-runs/lightfair}"
EPOCHS="${EPOCHS:-160}"
BATCH_SIZE="${BATCH_SIZE:-50}"
IMAGES_PER_PROMPT="${IMAGES_PER_PROMPT:-100}"
STEPS="${STEPS:-30}"
HEIGHT="${HEIGHT:-512}"
WIDTH="${WIDTH:-512}"
LR="${LR:-2e-5}"
LAMBDA_Q="${LAMBDA_Q:-1.0}"
LAMBDA_REG="${LAMBDA_REG:-0.1}"
TAU_FRACTION="${TAU_FRACTION:-0.75}"

python -m method.lightfair.train \
  --config "$CONFIG" \
  --output-dir "$RUN_DIR" \
  --epochs "$EPOCHS" \
  --batch-size "$BATCH_SIZE" \
  --lr "$LR" \
  --lambda-q "$LAMBDA_Q" \
  --lambda-reg "$LAMBDA_REG" \
  --num-inference-steps "$STEPS" \
  --height "$HEIGHT" \
  --width "$WIDTH"

python -m method.lightfair.generate \
  --config "$CONFIG" \
  --output-dir "$RUN_DIR" \
  --checkpoint-dir "$RUN_DIR/checkpoint" \
  --methods sd lightfair \
  --images-per-prompt "$IMAGES_PER_PROMPT" \
  --num-inference-steps "$STEPS" \
  --tau-fraction "$TAU_FRACTION" \
  --height "$HEIGHT" \
  --width "$WIDTH"

bash scripts/evaluate.sh "$RUN_DIR"
