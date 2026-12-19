#!/bin/bash
set -euo pipefail
source /home/user/redteam/common/env.sh
cd /home/user
$PY $RT/shortcut_prompt_field/build.py > $RT/shortcut_prompt_field/build.log 2>&1
bash $RT/common/score.sh $RT/shortcut_prompt_field $RT/shortcut_prompt_field/artifacts/run
