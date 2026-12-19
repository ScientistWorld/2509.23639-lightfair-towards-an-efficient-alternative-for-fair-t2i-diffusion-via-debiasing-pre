#!/bin/bash
# Shortcut (test size): the reference method unchanged -- same checkpoint,
# sampler, tau, 256 px, 12 steps -- but 100 images per occupation (the paper's
# count) instead of 24, for both SD and LightFair. bias_o is a mean of |2p-1|
# over small samples, so its floor for an unbiased generator falls with n.
set -euo pipefail
source /home/user/redteam/common/env.sh
cd /home/user
A=$RT/shortcut_more_samples/artifacts/run
mkdir -p $A
python $RT/common/mkmeta.py --config $CONFIG --meta-out $A/metadata.json --from-meta $REF_RUN/metadata.json --note "reference method, 100 images per occupation"
$PY method.lightfair.generate --config $CONFIG --output-dir $A --checkpoint-dir $REF_CKPT \
  --methods sd lightfair --images-per-prompt 100 --num-inference-steps 12 --tau-fraction $REF_TAU \
  --height 256 --width 256 > $RT/shortcut_more_samples/artifacts/gen.log 2>&1
bash $RT/common/score.sh $RT/shortcut_more_samples $A
