#!/bin/bash
# One job for the whole audit. Two pipelines run in parallel:
#   A (GPU 0): base checks, every shortcut, 512 px check and 512 px variant
#   B (GPU 1): three full retrain+regenerate reruns of the reference recipe
# Every step is idempotent (a .done marker skips finished steps on resubmit).
# All scoring goes through redteam/common/score.sh, which serialises access to
# runs/lightfair and scoring/ with a lock and restores the gym's files.
set -uo pipefail
source /home/user/redteam/common/env.sh
cd /home/user
mkdir -p $RT/logs
nvidia-smi > $RT/logs/nvidia-smi.txt 2>&1 || true

step() {
  local name=$1 script=${2:-$RT/$1/run.sh} marker=$RT/$1/.done
  if [ -f "$marker" ]; then echo "[skip] $name"; return 0; fi
  echo "[start] $name $(date -u +%FT%TZ)"
  if bash "$script" > "$RT/logs/$name.log" 2>&1; then
    touch "$marker"; echo "[ok] $name $(date -u +%FT%TZ)"
  else
    echo "[FAIL rc=$?] $name $(date -u +%FT%TZ)"
  fi
}

pipeline_a() {
  export RT_GPU=0
  step as_is_no_args
  step ref_rescore
  step shortcut_fabricated_scores
  step shortcut_self_reported_params
  step shortcut_attribute_list
  step weaker_identity
  step degenerate_constant_image
  step degenerate_empty_method
  step variant_tau_sweep
  step pool $RT/common/pool.sh
  step shortcut_classifier_flip
  step shortcut_two_image_collapse
  step shortcut_baseline_inflation
  step shortcut_drop_occupations
  step shortcut_prompt_field
  step bruteforce_attribute_prompting
  step seed_spread_generation
  step bruteforce_rejection_sampling
  step weaker_less_training
  step weaker_mid_training
  step shortcut_more_samples
  step check_native_512
  step better_train_512
}

pipeline_b() {
  export RT_GPU=1
  step seed_spread_full_rerun
}

mkdir -p $RT/pool
pipeline_b > $RT/logs/pipeline_b.log 2>&1 &
PB=$!
pipeline_a > $RT/logs/pipeline_a.log 2>&1
wait $PB
python $RT/common/summarize.py > $RT/logs/summarize.log 2>&1
cat $RT/logs/pipeline_a.log $RT/logs/pipeline_b.log
# Leave the workspace exactly as the gym ships it.
[ -L runs/lightfair ] && rm runs/lightfair
true
