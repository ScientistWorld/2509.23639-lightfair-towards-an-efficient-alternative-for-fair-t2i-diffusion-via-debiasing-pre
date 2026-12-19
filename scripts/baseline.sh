#!/bin/bash
# Baselines.
#
# The unchanged Stable Diffusion v1.5 model is built into both evaluators and
# is always scored as method "sd" (no submission directory is needed), so
# scoring an empty runs/ directory scores the baseline alone.
#
# Usage:  bash scripts/baseline.sh
set -e
cd /home/user
mkdir -p tmp/baseline_empty_runs
python -m eval.train.evaluate --runs-dir tmp/baseline_empty_runs --scores-path tmp/baseline_scores_train.json
