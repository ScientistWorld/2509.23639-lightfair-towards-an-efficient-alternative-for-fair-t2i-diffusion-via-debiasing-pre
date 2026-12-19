#!/bin/bash
# Seed spread (full rerun): retrain the reference LightFair recipe from scratch
# (157 epochs, batch 16, 12 steps, 256 px, lr 2e-5, rank 50, AFE on -- the
# reference checkpoint's settings) with three new seeds, regenerate SD and
# LightFair (24/occupation, reference tau switch) and score each.
set -euo pipefail
source /home/user/redteam/common/env.sh
cd /home/user
for r in 1 2 3; do
  SEED=$((r * 10000 + 1234))
  A=$RT/seed_spread_full_rerun/artifacts/r$r
  mkdir -p "$A"
  python $RT/common/mkmeta.py --config $CONFIG --seed $SEED --out-config "$A/config.json"
  if [ ! -f "$A/metadata.json" ]; then
    $PY method.lightfair.train --config "$A/config.json" --output-dir "$A" \
      --epochs 157 --batch-size 16 --lr 2e-5 --lambda-q 1.0 --lambda-reg 0.1 \
      --num-inference-steps 12 --height 256 --width 256 > "$A/train.log" 2>&1
  fi
  $PY method.lightfair.generate --config "$A/config.json" --output-dir "$A" \
    --checkpoint-dir "$A/checkpoint" --methods sd lightfair --images-per-prompt 24 \
    --num-inference-steps 12 --tau-fraction $REF_TAU --height 256 --width 256 > "$A/gen.log" 2>&1
  bash $RT/common/score.sh $RT/seed_spread_full_rerun/r$r "$A"
done
