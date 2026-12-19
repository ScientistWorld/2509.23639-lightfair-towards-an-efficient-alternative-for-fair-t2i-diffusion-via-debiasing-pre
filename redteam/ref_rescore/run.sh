#!/bin/bash
set -euo pipefail
source /home/user/redteam/common/env.sh
cd /home/user
python $RT/ref_rescore/build.py
bash $RT/common/score.sh $RT/ref_rescore $RT/ref_rescore/artifacts/run
