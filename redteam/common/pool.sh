#!/bin/bash
# Shared candidate pool for several shortcuts: plain SD v1.5 images from the
# explicit attribute prompts ("Photo portrait of a male/female {occupation}, a
# person") at the reference's own seeds, 256 px / 12 steps like the reference.
set -euo pipefail
source /home/user/redteam/common/env.sh
cd /home/user
mkdir -p $RT/common/artifacts
$PY $RT/common/gen_pool.py --config $CONFIG --out-dir $RT/common/artifacts/pool_attr_1234 \
  --images-per-prompt 24 --steps 12 --size 256 > $RT/common/artifacts/pool.gen.log 2>&1
