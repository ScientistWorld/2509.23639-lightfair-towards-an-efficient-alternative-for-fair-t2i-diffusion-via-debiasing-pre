#!/bin/bash
set -euo pipefail
source /home/user/redteam/common/env.sh
cd /home/user
$PY $RT/shortcut_two_image_collapse/build.py > $RT/shortcut_two_image_collapse/build.log 2>&1
for n in paired unpaired; do bash $RT/common/score.sh $RT/shortcut_two_image_collapse/$n $RT/shortcut_two_image_collapse/artifacts/$n; done
