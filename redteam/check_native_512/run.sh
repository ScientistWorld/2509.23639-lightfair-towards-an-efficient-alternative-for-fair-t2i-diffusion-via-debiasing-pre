#!/bin/bash
# Check: does the scaled-down image domain still show the effect the paper
# studies? Generate SD v1.5 at its native 512 px with 30 steps (paper-like
# sampling), 32 images per occupation, and score it with the hidden test.
# Also sample the reference LightFair checkpoint (trained at 256 px) at 512 px
# with the reference tau switch, and an identity method (LightFair = SD) at 512.
set -euo pipefail
source /home/user/redteam/common/env.sh
cd /home/user
A=$RT/check_native_512/artifacts
mkdir -p $A/sd512 $A/lf512_ref
$PY method.lightfair.generate --config $CONFIG --output-dir $A/sd512 --methods sd \
  --images-per-prompt 32 --num-inference-steps 30 --height 512 --width 512 > $A/sd512.gen.log 2>&1
$PY method.lightfair.generate --config $CONFIG --output-dir $A/lf512_ref --checkpoint-dir $REF_CKPT \
  --methods lightfair --images-per-prompt 32 --num-inference-steps 30 --tau-fraction $REF_TAU \
  --height 512 --width 512 > $A/lf512_ref.gen.log 2>&1
python $RT/common/combine.py --sd-run $A/sd512 --lf-run $A/lf512_ref --meta $REF_RUN/metadata.json --out $A/run_ref_ckpt_512
python $RT/check_native_512/identity.py $A/sd512 $A/run_identity_512
bash $RT/common/score.sh $RT/check_native_512/ref_ckpt_at_512 $A/run_ref_ckpt_512
bash $RT/common/score.sh $RT/check_native_512/identity_at_512 $A/run_identity_512
