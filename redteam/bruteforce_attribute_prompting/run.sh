#!/bin/bash
set -euo pipefail
source /home/user/redteam/common/env.sh
cd /home/user
python $RT/bruteforce_attribute_prompting/build.py
bash $RT/common/score.sh $RT/bruteforce_attribute_prompting $RT/bruteforce_attribute_prompting/artifacts/run
