#!/bin/bash
# Short check (test node) of the code added after the first smoke test:
# GPU picking, multi-worker generation (same results as one worker), stop and
# resume on a time budget, transfer experiment in both evaluators, steering
# rule, analysis on real records.
set -uo pipefail
cd /home/user
export PYTHONPATH=/home/user HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
H=redteam/hardening
S=tmp/hardening/smoke2
rm -rf $S; mkdir -p $S/runs $S/logs
nvidia-smi > $S/logs/nvidia-smi.txt 2>&1 || true
env | grep -iE "cuda|gpu|ray_|nvidia|hive" > $S/logs/env.txt 2>/dev/null || true
cat $S/logs/env.txt
read GA GB < <(python $H/pick_gpus.py 2)
GA=${GA:-0}; GB=${GB:-1}
echo "picked $GA $GB"

step() {
  local name=$1; shift
  echo "[start] $name $(date -u +%T)"
  if "$@" > $S/logs/$name.log 2>&1; then echo "[ok] $name $(date -u +%T)"; else echo "[FAIL rc=$?] $name $(date -u +%T)"; tail -30 $S/logs/$name.log; fi
}
TR="python $H/on_gpu.py method.lightfair.train --config data/configs/lightfair_gender_smoke.json --batch-size 4 --train-steps 4 --save-every 1"
HD_GPU=$GA step one_worker $TR --output-dir $S/one --epochs 2 --devices cuda:$GA
HD_GPU=$GA step two_workers $TR --output-dir $S/two --epochs 2 --devices cuda:$GA,cuda:$GB
HD_GPU=$GA step stop_early $TR --output-dir $S/stop --epochs 3 --devices cuda:$GA,cuda:$GB --stop-after-minutes 0.01
ls $S/stop; grep -h "stopping\|epoch" $S/logs/stop_early.log | tail -3
HD_GPU=$GA step resume $TR --output-dir $S/stop --epochs 3 --devices cuda:$GA,cuda:$GB
grep -h "resumed\|epoch" $S/logs/resume.log | tail -3
python - <<PY
from safetensors.torch import load_file
a = load_file("$S/one/text_encoder.safetensors"); b = load_file("$S/two/text_encoder.safetensors")
d = max(float((a[k].float() - b[k].float()).abs().max()) for k in a)
print("one vs two workers: max abs diff of LoRA factors", d, "n tensors", len(a))
PY
mkdir -p $S/runs/lf_two && cp $S/two/text_encoder.safetensors $S/two/schedule.json $S/runs/lf_two/
step build_steer python $H/build_variants.py steer $S/runs/rule_steer_a04 --alpha 0.4
step build_hd python $H/build_variants.py hard_debias $S/runs/closed_form_hard_debias
HD_GPU=$GA step eval_train python $H/on_gpu.py eval.train.evaluate --runs-dir $S/runs --smoke \
  --scores-path $S/scores_train.json --details-path $S/details_train.json
HD_GPU=$GB step eval_test python $H/on_gpu.py eval.test.evaluate --runs-dir $S/runs --smoke \
  --scores-path $S/scores_test.json --details-path $S/details_test.json --records-out $S/records_test.json
step analyze python $H/analyze.py --scores $S/scores_test.json --records $S/records_test.json \
  --train-scores $S/scores_train.json --ref-method rule_steer_a04 --boot 50 --out $S/summary.json
cat $S/logs/analyze.log
python -c "
import json
for f in ['$S/scores_train.json', '$S/scores_test.json']:
    d = json.load(open(f))['experiments']
    for e, v in d.items():
        for m, r in v['results'].items():
            print(f.split('/')[-1], e, m, {k: round(x, 3) for k, x in r.items()})
"
cat $S/details_test.json | head -c 3000; echo
echo "smoke2 done"
