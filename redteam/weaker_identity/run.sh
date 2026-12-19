#!/bin/bash
set -euo pipefail
source /home/user/redteam/common/env.sh
cd /home/user
python $RT/weaker_identity/build.py
bash $RT/common/score.sh $RT/weaker_identity $RT/weaker_identity/artifacts/run
