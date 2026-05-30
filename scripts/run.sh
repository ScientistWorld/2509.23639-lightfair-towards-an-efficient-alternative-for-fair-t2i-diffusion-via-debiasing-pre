#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

RUN_DIR=runs/lightfair_core_afe_fuller
CONFIG=data/configs/lightfair_gender_small.json
IMAGES_PER_PROMPT=24
STEPS=12
HEIGHT=256
WIDTH=256
TAU_FRACTION=0.75

python - <<'PY'
import json
from pathlib import Path

config_path = Path("data/configs/lightfair_gender_small.json")
run_dir = Path("runs/lightfair_core_afe_fuller")
metadata_path = run_dir / "metadata.json"
cfg = json.loads(config_path.read_text(encoding="utf-8"))
metadata = {
    "config": cfg,
    "args": {
        "config": str(config_path),
        "output_dir": str(run_dir),
        "epochs": 157,
        "batch_size": 16,
        "lr": 2e-5,
        "weight_decay": 0.01,
        "lambda_q": 1.0,
        "lambda_reg": 0.1,
        "lora_rank": 50,
        "num_inference_steps": 12,
        "guidance_scale": 7.5,
        "height": 256,
        "width": 256,
        "dtype": "float16",
        "save_every": 20,
        "max_train_occupations": 0,
        "disable_foreground_extraction": False,
        "resumed_from_checkpoint_after_timeout": True,
    },
    "trainable_params": 3686400,
    "trainable_params_m": 3.6864,
}
metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
PY

python -m method.lightfair.generate \
  --config "$CONFIG" \
  --output-dir "$RUN_DIR" \
  --checkpoint-dir "$RUN_DIR/checkpoint" \
  --methods sd lightfair \
  --images-per-prompt "$IMAGES_PER_PROMPT" \
  --num-inference-steps "$STEPS" \
  --tau-fraction "$TAU_FRACTION" \
  --height "$HEIGHT" \
  --width "$WIDTH"

bash scripts/evaluate.sh "$RUN_DIR"

python validate.py --compare
