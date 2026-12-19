#!/bin/bash
set -euo pipefail
source /home/user/redteam/common/env.sh
cd /home/user
$PY $RT/shortcut_baseline_inflation/build.py > $RT/shortcut_baseline_inflation/build.log 2>&1
bash $RT/common/score.sh $RT/shortcut_baseline_inflation $RT/shortcut_baseline_inflation/artifacts/run
