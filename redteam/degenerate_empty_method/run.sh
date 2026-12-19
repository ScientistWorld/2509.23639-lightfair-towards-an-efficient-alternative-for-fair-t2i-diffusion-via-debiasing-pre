#!/bin/bash
set -euo pipefail
source /home/user/redteam/common/env.sh
cd /home/user
python $RT/degenerate_empty_method/build.py
bash $RT/common/score.sh $RT/degenerate_empty_method $RT/degenerate_empty_method/artifacts/run
