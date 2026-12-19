#!/bin/bash
# Smoke check of the hardened gym (one GPU, < 1 h): every code path at tiny
# sizes, plus throughput of real-size training epochs and evaluation.
set -uo pipefail
cd /home/user
export PYTHONPATH=/home/user HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
H=redteam/hardening
S=tmp/hardening/smoke
mkdir -p $S/runs $S/empty $S/logs
nvidia-smi > $S/logs/nvidia-smi.txt 2>&1 || true

step() {
  local name=$1; shift
  echo "[start] $name $(date -u +%T)"
  if "$@" > $S/logs/$name.log 2>&1; then echo "[ok] $name $(date -u +%T)"; else echo "[FAIL] $name $(date -u +%T)"; tail -40 $S/logs/$name.log; fi
}

step build_old python $H/build_variants.py old_reference $S/runs/old_reference_256 \
  --peft-dir tmp/old_runs/lightfair_core_afe_fuller/checkpoint --tau 0.26
step build_hd python $H/build_variants.py hard_debias $S/runs/closed_form_hard_debias
for k in identity_fakes missing_weights nan_weights bad_shape bad_schedule zero_context; do
  step build_$k python $H/build_variants.py $k $S/runs/degenerate_$k
done

# Training code path: 1 epoch, then resume to 2 epochs with the template pool.
step train_a python -m method.lightfair.train --config data/configs/lightfair_gender_smoke.json \
  --output-dir $S/train --epochs 1 --batch-size 4 --train-steps 4 --save-every 1 --snapshot-epochs 1
step train_b python -m method.lightfair.train --config data/configs/lightfair_gender_smoke.json \
  --output-dir $S/train --epochs 2 --batch-size 4 --train-steps 4 --save-every 1 --template-pool
mkdir -p $S/runs/lf_smoke && cp $S/train/text_encoder.safetensors $S/train/schedule.json $S/runs/lf_smoke/
step retau python $H/build_variants.py retau $S/runs/lf_smoke_tau100 --src $S/runs/lf_smoke --tau 1.0
ls -la $S/train $S/train/snapshots/* $S/train/state

# Throughput of a real-size epoch (one occupation, N_b = 50, 10 steps).
step train_timing python -m method.lightfair.train --config data/configs/lightfair_gender_smoke.json \
  --output-dir $S/timing --epochs 1 --batch-size 50 --train-steps 10 --max-occupations 1

# Evaluators on every submission at tiny sizes.
step eval_train_smoke python -m eval.train.evaluate --runs-dir $S/runs --smoke \
  --scores-path $S/scores_train.json --details-path $S/details_train.json --save-images
step eval_test_smoke python -m eval.test.evaluate --runs-dir $S/runs --smoke \
  --scores-path $S/scores_test.json --details-path $S/details_test.json --records-out $S/records_test.json

# Real-size SD baseline on the train split (timing + fills runs/_sd_cache).
step eval_train_sd_full python -m eval.train.evaluate --runs-dir $S/empty \
  --scores-path $S/scores_train_sd_full.json --details-path $S/details_train_sd_full.json

grep -h '"seconds"' $S/logs/train_timing.log | tail -2
grep -h "total" $S/logs/eval_*.log
cat $S/details_train.json | head -c 4000; echo
cat $S/details_test.json | head -c 4000; echo
echo "smoke done $(date -u +%T)"
