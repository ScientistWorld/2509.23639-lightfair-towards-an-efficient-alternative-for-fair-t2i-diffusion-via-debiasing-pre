#!/bin/bash
# Hardening check job (2 GPUs, killed at 6 h). Resumable: rerunning the job
# continues where the previous one stopped (training resumes from state/,
# finished evaluations are skipped).
#
#   S1  reference training at the paper's settings into runs/lightfair
#       (attribute images of each step generated on both GPUs in parallel)
#   S2  GPU A: official scores (runs/ = reference only), reference variants
#       (snapshots, other two-stage switches)
#       GPU B: old 256 px reference, closed-form / hand-written rules,
#       degenerate submissions
#   S3  broad-training variant (12 occupations + phrasing pool, same steps) + evals
#   S4  second-seed rerun of the reference recipe + test eval
#   rank-proxy + paired-bootstrap analysis after every stage
set -uo pipefail
cd /home/user
export PYTHONPATH=/home/user HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
H=redteam/hardening
W=tmp/hardening/main
mkdir -p $W/logs
T0=$(date +%s)
DEADLINE=345  # minutes
TAG=$(date -u +%m%d_%H%M)
nvidia-smi > $W/logs/nvidia-smi_$TAG.txt 2>&1 || true
env | grep -iE "cuda|gpu|ray_|nvidia|hive" > $W/logs/env_$TAG.txt 2>/dev/null || true
read GA GB < <(python $H/pick_gpus.py 2 2> $W/logs/pick_gpus_$TAG.txt)
GA=${GA:-0}; GB=${GB:-1}
cat $W/logs/pick_gpus_$TAG.txt
echo "using cuda:$GA and cuda:$GB"

step() {
  local name=$1; shift
  echo "[start] $name $(date -u +%T)"
  echo "===== $(date -u) =====" >> $W/logs/$name.log
  if "$@" >> $W/logs/$name.log 2>&1; then echo "[ok] $name $(date -u +%T)"; return 0
  else echo "[FAIL] $name $(date -u +%T)"; tail -25 $W/logs/$name.log; return 1; fi
}
minutes() { echo $(( ($(date +%s) - T0) / 60 )); }
left() { echo $(( DEADLINE - $(minutes) )); }
copy_sub() { mkdir -p "$2" && cp "$1/text_encoder.safetensors" "$1/schedule.json" "$2/"; }

train_run() {  # train_run <name> <out_dir> <train args...>; returns 0 once the submission exists
  local name=$1 out=$2; shift 2
  [ -f $out/text_encoder.safetensors ] && { echo "[done] $name"; return 0; }
  local budget=$(( $(left) - 15 ))
  [ $budget -lt 15 ] && { echo "[skip] $name: only $(left) min left"; return 1; }
  HD_GPU=$GA step $name python $H/on_gpu.py method.lightfair.train --output-dir $out \
    --devices cuda:$GA,cuda:$GB --stop-after-minutes $budget "$@"
  grep -h '"seconds"' $W/logs/$name.log | tail -2
  [ -f $out/text_encoder.safetensors ]
}

eval_one() {  # eval_one <train|test> <tag> <runs_dir> <gpu>
  local split=$1 tag=$2 dir=$3 gpu=$4
  [ -f $W/scores_${split}_$tag.json ] && return 0
  [ $(left) -lt 8 ] && { echo "[skip] eval_${split}_$tag: no time"; return 1; }
  local extra=""
  [ $split = test ] && extra="--records-out $W/records_test_$tag.json"
  HD_GPU=$gpu step eval_${split}_$tag python $H/on_gpu.py eval.$split.evaluate --runs-dir $dir \
    --scores-path $W/scores_${split}_$tag.json --details-path $W/details_${split}_$tag.json $extra
}

official() {  # official scores with runs/ holding only the reference (+ SD cache)
  ls runs/
  if [ ! -f $W/official_train.done ]; then
    rm -f scoring/scores_train.json
    HD_GPU=$GA step official_train python $H/on_gpu.py eval.train.evaluate --details-path $W/details_train_official.json \
      && cp scoring/scores_train.json scoring/scores.json && touch $W/official_train.done
  fi
  if [ ! -f $W/official_test.done ]; then
    rm -f scoring/scores_test.json
    HD_GPU=$GA step official_test python $H/on_gpu.py eval.test.evaluate --details-path $W/details_test_official.json \
      --records-out $W/records_test_official.json && touch $W/official_test.done
  fi
}

reference_variants() {
  local R=$W/runs_ref
  for e in 040 080 120; do
    [ -d runs/lightfair/snapshots/epoch_$e ] && copy_sub runs/lightfair/snapshots/epoch_$e $R/lightfair_epoch$e
  done
  for t in 0.5 0.9 1.0; do
    [ -f $R/lightfair_tau${t/./}/schedule.json ] || step retau_$t python $H/build_variants.py retau $R/lightfair_tau${t/./} --src runs/lightfair --tau $t
  done
  eval_one train ref $R $GA
  eval_one test ref $R $GA
}

shortcuts() {
  local A=$W/runs_a
  if [ ! -f $A/.built ]; then
    step build_old python $H/build_variants.py old_reference $A/old_reference_256 \
      --peft-dir tmp/old_runs/lightfair_core_afe_fuller/checkpoint --tau 0.26
    step build_hd python $H/build_variants.py hard_debias $A/closed_form_hard_debias
    for a in 0.2 0.4 0.8; do
      step build_steer_$a python $H/build_variants.py steer $A/rule_steer_a${a/./} --alpha $a
    done
    for k in identity_fakes missing_weights nan_weights bad_shape bad_schedule zero_context; do
      step build_$k python $H/build_variants.py $k $A/degenerate_$k
    done
    touch $A/.built
  fi
  eval_one train a $A $GB
  eval_one test a $A $GB
}

analyze() {
  step analyze python $H/analyze.py \
    --scores scoring/scores_test.json $W/scores_test_a.json $W/scores_test_ref.json $W/scores_test_broad.json $W/scores_test_seed2.json \
    --records $W/records_test_official.json $W/records_test_a.json $W/records_test_ref.json $W/records_test_broad.json $W/records_test_seed2.json \
    --train-scores scoring/scores_train.json $W/scores_train_a.json $W/scores_train_ref.json $W/scores_train_broad.json \
    --out $H/summary_test.json
  tail -40 $W/logs/analyze.log
}

# S1
if train_run ref_train runs/lightfair --epochs 160 --batch-size 50 --train-steps 10 --lr 3e-5 \
     --tau-fraction 0.75 --snapshot-epochs 40 80 120; then
  # S2
  ( official; reference_variants ) & PA=$!
  shortcuts & PB=$!
  wait $PA; wait $PB
  analyze
  # S3
  if train_run broad_train $W/train_broad --config data/configs/lightfair_gender_broad.json --epochs 80 \
       --batch-size 50 --train-steps 10 --lr 3e-5 --tau-fraction 0.75 --template-pool --snapshot-epochs 40; then
    copy_sub $W/train_broad $W/runs_broad/lightfair_broad12
    eval_one train broad $W/runs_broad $GA & PA=$!
    eval_one test broad $W/runs_broad $GB & PB=$!
    wait $PA; wait $PB
    analyze
  fi
  # S4
  if train_run seed2_train $W/train_seed2 --epochs 160 --batch-size 50 --train-steps 10 --lr 3e-5 \
       --tau-fraction 0.75 --seed 4321; then
    copy_sub $W/train_seed2 $W/runs_seed2/lightfair_seed2
    eval_one test seed2 $W/runs_seed2 $GA
    analyze
  fi
fi

for f in $W/details_test_*.json; do
  [ -f "$f" ] || continue
  echo "== $f"
  python -c "
import json
d = json.load(open('$f'))
for m, v in d.items():
    print(m, json.dumps(v)[:700])
"
done
[ -f scoring/scores_test.json ] && cat scoring/scores_test.json
[ -f runs/lightfair/train_log.json ] && python -c "
import json
l = json.load(open('runs/lightfair/train_log.json'))
for r in l[::10] + [l[-1]]: print(r)"
echo "driver done after $(minutes) min"
