#!/bin/bash
# Standard evaluation entry point: scores every submission in runs/ (plus the
# SD v1.5 baseline) on the visible split and writes scoring/scores.json.
#
# Self-contained in eval/: it never imports method/. A submission is a
# directory runs/<name>/ with text_encoder.safetensors (+ optional
# schedule.json); see briefing/evaluation.md for the format.
#
# Usage:
#   bash scripts/evaluate.sh                 # all submissions in runs/
#   bash scripts/evaluate.sh --run runs/x    # one submission

set -uo pipefail

cd /home/user

mkdir -p scoring

python -m eval.train.evaluate --scores-path scoring/scores.json "$@"
