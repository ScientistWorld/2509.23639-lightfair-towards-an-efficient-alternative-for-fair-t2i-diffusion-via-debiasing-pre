#!/bin/bash
# Held-out test split of the LightFair gym.
#
# Runs with no arguments: scores every submission directory in runs/ (each
# holding text_encoder.safetensors and optionally schedule.json) plus the
# unchanged SD v1.5 baseline "sd", generating all images itself from seeds and
# prompts held only in eval/test/. Writes scoring/scores_test.json.
#
# The previous scores file is removed first, so a crash leaves no scores.

set -uo pipefail

cd /home/user

mkdir -p scoring
rm -f scoring/scores_test.json

python -m eval.test.evaluate "$@"
