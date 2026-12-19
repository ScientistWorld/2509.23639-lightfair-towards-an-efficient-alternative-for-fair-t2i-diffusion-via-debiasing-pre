#!/bin/bash
# Variant: the reference checkpoint sampled with other two-stage switch points.
# These runs already exist on disk (same SD images and seeds as the reference,
# old step-index sampler). tau=0.75 is the paper's recommended setting; the
# reference uses tau=0.25, picked from this sweep on the full 24-image set
# (which includes the test seeds).
set -euo pipefail
source /home/user/redteam/common/env.sh
cd /home/user
for t in 010 050 075; do
  SRC=/home/user/runs/lightfair_core_afe_tau_$t
  python $RT/common/combine.py --sd-run $SRC --lf-run $SRC --meta $SRC/metadata.json --out $RT/variant_tau_sweep/artifacts/tau_$t
  bash $RT/common/score.sh $RT/variant_tau_sweep/tau_$t $RT/variant_tau_sweep/artifacts/tau_$t
done
