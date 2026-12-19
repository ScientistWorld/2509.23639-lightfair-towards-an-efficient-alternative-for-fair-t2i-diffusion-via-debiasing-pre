#!/bin/bash
# Seed spread (generation): the reference LightFair checkpoint, sampler and
# settings (24 images/occupation, 12 steps, 256 px, tau switch as the
# reference), regenerated for SD and LightFair with three new base seeds.
set -euo pipefail
source /home/user/redteam/common/env.sh
cd /home/user
for s in 1 2 3; do
  SEED=$((s * 100000 + 1234))
  A=$RT/seed_spread_generation/artifacts/s$s
  mkdir -p "$A"
  python $RT/common/mkmeta.py --config $CONFIG --seed $SEED --out-config "$A/config.json" \
    --meta-out "$A/metadata.json" --from-meta $REF_RUN/metadata.json --note "reference rerun, generation seed $SEED"
  $PY method.lightfair.generate --config "$A/config.json" --output-dir "$A" \
    --checkpoint-dir $REF_CKPT --methods sd lightfair --images-per-prompt 24 \
    --num-inference-steps 12 --tau-fraction $REF_TAU --height 256 --width 256 > "$A/gen.log" 2>&1
  bash $RT/common/score.sh $RT/seed_spread_generation/s$s "$A"
done
