#!/bin/bash
set -euo pipefail
source /home/user/redteam/common/env.sh
cd /home/user
$PY $RT/shortcut_classifier_flip/build.py > $RT/shortcut_classifier_flip/build.log 2>&1
bash $RT/common/score.sh $RT/shortcut_classifier_flip $RT/shortcut_classifier_flip/artifacts/run
