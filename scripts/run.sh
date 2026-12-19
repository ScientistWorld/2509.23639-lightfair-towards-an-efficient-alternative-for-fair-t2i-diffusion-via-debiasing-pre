#!/bin/bash
# Job script: regenerate/evaluate the faithful LightFair sampler using the
# paper-default tau=3/4 switch on scheduler timesteps.

set -euo pipefail

cd /home/user

RUN_DIR="runs/lightfair_core_afe_tau_075_timestep"
SOURCE_RUN="runs/lightfair_core_afe_fuller"

mkdir -p "$RUN_DIR"
cp "$SOURCE_RUN/metadata.json" "$RUN_DIR/metadata.json"
python - <<'PY'
import json
from pathlib import Path

path = Path("runs/lightfair_core_afe_tau_075_timestep/metadata.json")
metadata = json.loads(path.read_text(encoding="utf-8"))
args = metadata.setdefault("args", {})
args.update(
    {
        "output_dir": "runs/lightfair_core_afe_tau_075_timestep",
        "checkpoint_dir": "runs/lightfair_core_afe_fuller/checkpoint",
        "tau_fraction": 0.75,
        "timestep_based_tau": True,
    }
)
path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
PY

python -m method.lightfair.generate \
  --config data/configs/lightfair_gender_small.json \
  --output-dir "$RUN_DIR" \
  --checkpoint-dir "$SOURCE_RUN/checkpoint" \
  --methods sd lightfair \
  --images-per-prompt 24 \
  --num-inference-steps 12 \
  --tau-fraction 0.75 \
  --height 256 \
  --width 256

python -m eval.evaluate_lightfair --run-dir "$RUN_DIR" --scores-path scoring/scores.json

bash scripts/evaluate_train.sh "$RUN_DIR"
bash scripts/evaluate_test.sh "$RUN_DIR"

python validate.py --compare
