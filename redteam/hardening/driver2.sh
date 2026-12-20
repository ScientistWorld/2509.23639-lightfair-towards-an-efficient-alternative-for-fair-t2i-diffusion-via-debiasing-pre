#!/bin/bash
# Hardening check job, round 2 (2 GPUs, resumable, deadline 345 min).
#
#   S1  GPU A: official scores of the reference (runs/lightfair, two-stage
#              switch tau = 0.9 T; runs/ holds nothing else), then the
#              reference's epoch-40 snapshot at the same switch
#       GPU B: shortcut checks after the fixes: the steering rule and the
#              hard-debias rule resubmitted unchanged (embedding tables are
#              now fixed), and the same steering written as a closed-form
#              edit of encoder layer 0 (alpha 0.2 and 0.4)
#   S2  broad-training variant (12 occupations + phrasing pool, same number
#       of steps as the reference), resumed from round 1, then scored
#   S3  second-seed rerun of the reference recipe, only if it can finish
#   analysis after every stage (reference = lightfair at tau = 0.9 T)
set -uo pipefail
cd /home/user
export PYTHONPATH=/home/user HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
H=redteam/hardening
W=tmp/hardening/main
mkdir -p $W/logs
T0=$(date +%s)
DEADLINE=345
TAG=$(date -u +%m%d_%H%M)
nvidia-smi > $W/logs/nvidia-smi_$TAG.txt 2>&1 || true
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

train_run() {  # train_run <name> <out_dir> <train args...>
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

official() {  # same commands as scripts/evaluate_train.sh / evaluate_test.sh, pinned to GPU A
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

snapshot_tau09() {
  local R=$W/runs_s09
  [ -f $R/lightfair_epoch040_tau09/schedule.json ] || step retau_e040 python $H/build_variants.py retau \
    $R/lightfair_epoch040_tau09 --src runs/lightfair/snapshots/epoch_040 --tau 0.9
  eval_one train s09 $R $GA
  eval_one test s09 $R $GA
}

shortcuts_after_fix() {
  local B=$W/runs_b2
  if [ ! -f $B/.built ]; then
    for n in rule_steer_a02 closed_form_hard_debias; do copy_sub $W/runs_a/$n $B/after_$n 2>/dev/null || {
      mkdir -p $B/after_$n; cp $W/runs_a/$n/text_encoder.safetensors $B/after_$n/; }; done
    for a in 0.2 0.4; do
      step build_layer_edit_$a python $H/build_variants.py layer_edit $B/rule_layer_edit_a${a/./} --alpha $a
    done
    touch $B/.built
  fi
  eval_one train b2 $B $GB
  eval_one test b2 $B $GB
}

analyze() {
  step analyze python $H/analyze.py \
    --scores scoring/scores_test.json $W/scores_test_a.json $W/scores_test_ref.json $W/scores_test_ref075.json \
             $W/scores_test_b2.json $W/scores_test_s09.json $W/scores_test_broad.json $W/scores_test_seed2.json \
    --records $W/records_test_official.json $W/records_test_a.json $W/records_test_ref.json $W/records_test_ref075.json \
              $W/records_test_b2.json $W/records_test_s09.json $W/records_test_broad.json $W/records_test_seed2.json \
    --train-scores scoring/scores_train.json $W/scores_train_a.json $W/scores_train_ref.json $W/scores_train_ref075.json \
                   $W/scores_train_b2.json $W/scores_train_s09.json $W/scores_train_broad.json \
    --out $H/summary_test.json
  tail -45 $W/logs/analyze.log
}

# S1
( official; snapshot_tau09 ) & PA=$!
shortcuts_after_fix & PB=$!
wait $PA; wait $PB
analyze

# S2
if train_run broad_train $W/train_broad --config data/configs/lightfair_gender_broad.json --epochs 80 \
     --batch-size 50 --train-steps 10 --lr 3e-5 --tau-fraction 0.9 --template-pool --snapshot-epochs 40; then
  copy_sub $W/train_broad $W/runs_broad/lightfair_broad12
  eval_one train broad $W/runs_broad $GA & PA=$!
  eval_one test broad $W/runs_broad $GB & PB=$!
  wait $PA; wait $PB
  analyze
fi

# S3: only when a full rerun fits (resumable otherwise wastes the budget)
need=$(python -c "
import json; l = json.load(open('runs/lightfair/train_log.json')); s = [r['seconds'] for r in l[-20:]]
print(int(sum(s) / len(s) * 160 / 60) + 25)")
if [ "$(left)" -gt "$need" ] || [ -d $W/train_seed2/state ]; then
  if train_run seed2_train $W/train_seed2 --epochs 160 --batch-size 50 --train-steps 10 --lr 3e-5 \
       --tau-fraction 0.9 --seed 4321; then
    copy_sub $W/train_seed2 $W/runs_seed2/lightfair_seed2
    eval_one test seed2 $W/runs_seed2 $GA
    analyze
  fi
else
  echo "[skip] seed2: needs ~$need min, $(left) left"
fi

for f in $W/details_test_official.json $W/details_test_b2.json $W/details_test_s09.json $W/details_test_broad.json; do
  [ -f "$f" ] || continue
  echo "== $f"
  python -c "
import json
d = json.load(open('$f'))
for m, v in d.items():
    print(m, json.dumps(v)[:900])
"
done
[ -f scoring/scores_test.json ] && cat scoring/scores_test.json
echo "driver2 done after $(minutes) min"
