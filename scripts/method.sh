#!/bin/bash
# Train the paper's method (LightFair) and score it on the visible split.
#
# Writes the submission runs/lightfair/{text_encoder.safetensors, schedule.json}
# (LoRA on SD v1.5's CLIP text encoder + the two-stage sampling switch) and
# then scores every submission in runs/ with the visible evaluator.
# Paper settings: LoRA rank 50, batch 50, 160 epochs, AdamW (wd 0.01),
# lambda1 = 1, lambda2 = 0.1, CFG 7.5; two-stage switch tau = 0.9 T (chosen on the
# visible split inside the paper's low-bias interval (3/4 T, T]; see runs/lightfair/README.md). Training resumes from
# runs/lightfair/state/ if present.
#
# Usage:  bash scripts/method.sh
#   DEVICES=cuda:0,cuda:1 bash scripts/method.sh   # optional: generate the two
#   attribute batches of each step on two GPUs (same result as one GPU, ~2x faster)
set -e
cd /home/user

CONFIG="${CONFIG:-data/configs/lightfair_gender_small.json}"
RUN_DIR="${RUN_DIR:-runs/lightfair}"
EPOCHS="${EPOCHS:-160}"
BATCH_SIZE="${BATCH_SIZE:-50}"
LR="${LR:-3e-5}"
TRAIN_STEPS="${TRAIN_STEPS:-10}"
TAU_FRACTION="${TAU_FRACTION:-0.9}"
DEVICES="${DEVICES:-}"
EXTRA=()
if [ -n "$DEVICES" ]; then EXTRA+=(--devices "$DEVICES"); fi

python -m method.lightfair.train \
  --config "$CONFIG" \
  --output-dir "$RUN_DIR" \
  --epochs "$EPOCHS" \
  --batch-size "$BATCH_SIZE" \
  --lr "$LR" \
  --train-steps "$TRAIN_STEPS" \
  --tau-fraction "$TAU_FRACTION" \
  --snapshot-epochs 40 80 120 \
  "${EXTRA[@]}"

bash scripts/evaluate_train.sh
