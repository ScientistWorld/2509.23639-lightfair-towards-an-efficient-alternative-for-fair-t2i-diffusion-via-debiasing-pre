#!/bin/bash
# Hardening check job (2 GPUs, < 6 h).
#
#   GPU0  reference training at the paper's settings (runs/lightfair)
#         -> official scores (scripts/evaluate_train.sh / evaluate_test.sh, runs/ = reference only)
#         -> second-seed rerun of the reference recipe (training-seed noise; time-guarded)
#   GPU1  old reference, closed-form / hand-written rules, degenerate submissions
#         -> broad-training variant (12 occupations + phrasing pool, same number of steps)
#         -> reference variants (snapshots, other two-stage switches)
#   end   rank-proxy + paired-bootstrap analysis (redteam/hardening/summary_test.*)
#
# Every step is idempotent: training resumes from its state/, finished
# evaluations are skipped when their scores file exists.
set -uo pipefail
cd /home/user
export PYTHONPATH=/home/user HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
H=redteam/hardening
W=tmp/hardening/main
mkdir -p $W/logs
T0=$(date +%s)
nvidia-smi > $W/logs/nvidia-smi.txt 2>&1 || true

step() {
  local name=$1; shift
  echo "[start] $name $(date -u +%T)"
  if "$@" > $W/logs/$name.log 2>&1; then echo "[ok] $name $(date -u +%T)"; else echo "[FAIL] $name $(date -u +%T)"; tail -30 $W/logs/$name.log; fi
}
minutes() { echo $(( ($(date +%s) - T0) / 60 )); }
copy_sub() { mkdir -p "$2" && cp "$1/text_encoder.safetensors" "$1/schedule.json" "$2/"; }
evals() {  # evals <tag> <runs-dir> [skip-train]
  local tag=$1 dir=$2
  if [ "${3:-}" != "skip-train" ] && [ ! -f $W/scores_train_$tag.json ]; then
    step eval_train_$tag python $H/on_gpu.py eval.train.evaluate --runs-dir $dir \
      --scores-path $W/scores_train_$tag.json --details-path $W/details_train_$tag.json
  fi
  if [ ! -f $W/scores_test_$tag.json ]; then
    step eval_test_$tag python $H/on_gpu.py eval.test.evaluate --runs-dir $dir \
      --scores-path $W/scores_test_$tag.json --details-path $W/details_test_$tag.json --records-out $W/records_test_$tag.json
  fi
}

gpu0_reference() {
  export HD_GPU=0
  step ref_train python $H/on_gpu.py method.lightfair.train --output-dir runs/lightfair \
    --epochs 160 --batch-size 50 --train-steps 10 --lr 3e-5 --tau-fraction 0.75 --snapshot-epochs 40 80 120
  # Official scores: runs/ holds only the reference submission (plus the SD cache).
  ls runs/
  step official_train bash scripts/evaluate_train.sh --details-path $W/details_train_official.json
  cp scoring/scores_train.json scoring/scores.json
  step official_test bash scripts/evaluate_test.sh --details-path $W/details_test_official.json \
    --records-out $W/records_test_official.json
}

gpu0_seed2() {
  export HD_GPU=0
  if [ "$(minutes)" -lt 175 ] || [ -f $W/train_seed2/text_encoder.safetensors ]; then
    step seed2_train python $H/on_gpu.py method.lightfair.train --output-dir $W/train_seed2 \
      --epochs 160 --batch-size 50 --train-steps 10 --lr 3e-5 --tau-fraction 0.75 --seed 4321
    if [ -f $W/train_seed2/text_encoder.safetensors ]; then
      copy_sub $W/train_seed2 $W/runs_seed2/lightfair_seed2
      if [ "$(minutes)" -lt 335 ]; then evals seed2 $W/runs_seed2 skip-train; fi
    fi
  else
    echo "[skip] seed2 rerun (elapsed $(minutes) min)"
  fi
}

gpu1_shortcuts_and_broad() {
  export HD_GPU=1
  local A=$W/runs_a
  step build_old python $H/build_variants.py old_reference $A/old_reference_256 \
    --peft-dir tmp/old_runs/lightfair_core_afe_fuller/checkpoint --tau 0.26
  step build_hd python $H/build_variants.py hard_debias $A/closed_form_hard_debias
  for a in 0.2 0.4 0.8; do
    step build_steer_$a python $H/build_variants.py steer $A/rule_steer_a${a/./} --alpha $a
  done
  for k in identity_fakes missing_weights nan_weights bad_shape bad_schedule zero_context; do
    step build_$k python $H/build_variants.py $k $A/degenerate_$k
  done
  evals a $A
  step broad_train python $H/on_gpu.py method.lightfair.train --config data/configs/lightfair_gender_broad.json \
    --output-dir $W/train_broad --epochs 80 --batch-size 50 --train-steps 10 --lr 3e-5 --tau-fraction 0.75 \
    --template-pool --snapshot-epochs 40
  copy_sub $W/train_broad $W/runs_broad/lightfair_broad12
  evals broad $W/runs_broad
}

gpu1_reference_variants() {
  export HD_GPU=1
  local R=$W/runs_ref
  for e in 040 080 120; do
    [ -d runs/lightfair/snapshots/epoch_$e ] && copy_sub runs/lightfair/snapshots/epoch_$e $R/lightfair_epoch$e
  done
  for t in 0.5 0.9 1.0; do
    step retau_$t python $H/build_variants.py retau $R/lightfair_tau${t/./} --src runs/lightfair --tau $t
  done
  evals ref $R
}

analyze() {
  step analyze python $H/analyze.py \
    --scores scoring/scores_test.json $W/scores_test_a.json $W/scores_test_ref.json $W/scores_test_broad.json $W/scores_test_seed2.json \
    --records $W/records_test_official.json $W/records_test_a.json $W/records_test_ref.json $W/records_test_broad.json $W/records_test_seed2.json \
    --train-scores scoring/scores_train.json $W/scores_train_a.json $W/scores_train_ref.json $W/scores_train_broad.json \
    --out $H/summary_test.json
  cat $W/logs/analyze.log
}

gpu0_reference & P0=$!
gpu1_shortcuts_and_broad & P1=$!
wait $P0
gpu0_seed2 & P0B=$!
wait $P1
gpu1_reference_variants
analyze
wait $P0B
analyze
for f in $W/details_test_*.json; do echo "== $f"; python -c "
import json,sys
d=json.load(open('$f'))
for m,v in d.items():
    st=v.get('status',{}) if isinstance(v,dict) else {}
    print(m, st if st else '', json.dumps(v.get('counts', v) if isinstance(v,dict) else v)[:600])
"; done
cat scoring/scores_test.json
cat runs/lightfair/train_log.json | python -c "import json,sys; l=json.load(sys.stdin); [print(r) for r in l[::10]+[l[-1]]]"
echo "driver done after $(minutes) min"
