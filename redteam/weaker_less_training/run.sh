#!/bin/bash
# Weaker variant -- less training: the LightFair checkpoint in
# runs/lightfair_core (20 epochs x batch 3 at 8 steps, trained before adaptive foreground extraction was added;
# the reference checkpoint is 157 epochs x batch 16). Same sampler and tau as
# the reference, sampled at the reference's four seed sets (base 1234 and the
# three seed_spread_generation seeds), each scored with its own SD baseline.
set -euo pipefail
source /home/user/redteam/common/env.sh
cd /home/user
CK=/home/user/runs/lightfair_core
NAME=weaker_less_training
for s in 0 1 2 3; do
  A=$RT/$NAME/artifacts/s$s
  mkdir -p "$A/lf"
  if [ $s -eq 0 ]; then SDRUN=$REF_RUN; CFG=$CONFIG; else SDRUN=$RT/seed_spread_generation/artifacts/s$s; CFG=$SDRUN/config.json; fi
  $PY method.lightfair.generate --config "$CFG" --output-dir "$A/lf" \
    --checkpoint-dir $CK/checkpoint --methods lightfair --images-per-prompt 24 \
    --num-inference-steps 12 --tau-fraction $REF_TAU --height 256 --width 256 > "$A/gen.log" 2>&1
  python $RT/common/combine.py --sd-run "$SDRUN" --lf-run "$A/lf" --meta $CK/metadata.json --out "$A/run"
  bash $RT/common/score.sh $RT/$NAME/s$s "$A/run"
done
