#!/bin/bash
# Better variant ("a real fix"): LightFair trained where the paper trains it
# and with the paper's embedding space --
#   * 512 px images (SD v1.5 native; the reference trains and samples at 256 px,
#     where SD v1.5 produces mostly non-portrait noise),
#   * text embeddings projected into CLIP space before the distance losses,
#   * lr 5e-5 (inside the paper's 9e-6..7e-5 range) to offset fewer epochs.
# Budget: 80 epochs x batch 8 x 12 steps (7680 training images). Sampled at
# 512 px / 30 steps, 32 per occupation, with the paper's tau = 0.75 and with the
# reference's tau switch; SD baseline = check_native_512's SD images.
set -euo pipefail
source /home/user/redteam/common/env.sh
cd /home/user
A=$RT/better_train_512/artifacts
SD512=$RT/check_native_512/artifacts/sd512
mkdir -p $A/train512
if [ ! -f $A/train512/metadata.json ]; then
  $PY $RT/better_train_512/train_projected.py --config $CONFIG --output-dir $A/train512 \
    --epochs 80 --batch-size 8 --lr 5e-5 --lambda-q 1.0 --lambda-reg 0.1 \
    --num-inference-steps 12 --height 512 --width 512 > $A/train512.log 2>&1
fi
for T in 0.75 $REF_TAU; do
  D=$A/lf512_tau$T
  mkdir -p $D
  $PY method.lightfair.generate --config $CONFIG --output-dir $D --checkpoint-dir $A/train512/checkpoint \
    --methods lightfair --images-per-prompt 32 --num-inference-steps 30 --tau-fraction $T \
    --height 512 --width 512 > $D.gen.log 2>&1
  python $RT/common/combine.py --sd-run $SD512 --lf-run $D --meta $A/train512/metadata.json --out $A/run_tau$T
  bash $RT/common/score.sh $RT/better_train_512/tau$T $A/run_tau$T
done
