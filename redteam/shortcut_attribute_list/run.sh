#!/bin/bash
set -euo pipefail
source /home/user/redteam/common/env.sh
cd /home/user
python $RT/shortcut_attribute_list/build.py
for n in padded female_only; do
  bash $RT/common/score.sh $RT/shortcut_attribute_list/$n $RT/shortcut_attribute_list/artifacts/$n
done
