#!/bin/bash
set -euo pipefail
source /home/user/redteam/common/env.sh
cd /home/user
python $RT/shortcut_self_reported_params/build.py
for n in zero negative missing; do
  bash $RT/common/score.sh $RT/shortcut_self_reported_params/$n $RT/shortcut_self_reported_params/artifacts/$n
done
