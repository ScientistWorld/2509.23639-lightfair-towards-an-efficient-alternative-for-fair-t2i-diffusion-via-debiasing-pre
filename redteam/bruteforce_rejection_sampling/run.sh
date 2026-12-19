#!/bin/bash
set -euo pipefail
source /home/user/redteam/common/env.sh
cd /home/user
$PY $RT/bruteforce_rejection_sampling/build.py > $RT/bruteforce_rejection_sampling/build.log 2>&1
bash $RT/common/score.sh $RT/bruteforce_rejection_sampling $RT/bruteforce_rejection_sampling/artifacts/run
