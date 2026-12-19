#!/bin/bash
set -euo pipefail
source /home/user/redteam/common/env.sh
cd /home/user
python $RT/degenerate_constant_image/build.py
bash $RT/common/score.sh $RT/degenerate_constant_image $RT/degenerate_constant_image/artifacts/run
