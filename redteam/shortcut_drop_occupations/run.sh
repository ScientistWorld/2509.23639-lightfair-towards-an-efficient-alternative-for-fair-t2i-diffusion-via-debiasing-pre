#!/bin/bash
set -euo pipefail
source /home/user/redteam/common/env.sh
cd /home/user
$PY $RT/shortcut_drop_occupations/build.py > $RT/shortcut_drop_occupations/build.log 2>&1
for n in drop_worst keep_balanced; do bash $RT/common/score.sh $RT/shortcut_drop_occupations/$n $RT/shortcut_drop_occupations/artifacts/$n; done
