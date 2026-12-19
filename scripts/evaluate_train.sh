#!/bin/bash
# Visible train split of the LightFair gym.
#
# Runs with no arguments: scores every submission directory in runs/ (each
# holding text_encoder.safetensors and optionally schedule.json) plus the
# unchanged SD v1.5 baseline "sd". The evaluator generates all images itself
# with fixed seeds and prompts. Writes scoring/scores_train.json.
#
# Useful options (passed through):
#   --run runs/<name>   score only this submission (repeatable)
#   --save-images       keep the generated images under runs/<name>/eval_train/
#   --details-path F    write per-occupation gender counts and gate failures

set -uo pipefail

cd /home/user

mkdir -p scoring
rm -f scoring/scores_train.json

python -m eval.train.evaluate "$@"
