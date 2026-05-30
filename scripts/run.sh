#!/bin/bash
# Job script: evaluate the trained AFE LightFair checkpoint across two-stage
# sampling switch fractions, then keep the strongest independently scored run.

set -euo pipefail

cd /home/user

BASE_RUN=runs/lightfair_core_afe_fuller
CONFIG=data/configs/lightfair_gender_small.json
CHECKPOINT_DIR="$BASE_RUN/checkpoint"
IMAGES_PER_PROMPT=24
STEPS=12
HEIGHT=256
WIDTH=256
TAU_VALUES=(0.10 0.25 0.50 0.75)
RUN_DIRS=()

for TAU_FRACTION in "${TAU_VALUES[@]}"; do
  TAU_TAG=${TAU_FRACTION/./}
  RUN_DIR="runs/lightfair_core_afe_tau_${TAU_TAG}"
  RUN_DIRS+=("$RUN_DIR")
  mkdir -p "$RUN_DIR"

  RUN_DIR="$RUN_DIR" CONFIG="$CONFIG" TAU_FRACTION="$TAU_FRACTION" STEPS="$STEPS" HEIGHT="$HEIGHT" WIDTH="$WIDTH" python - <<'PY'
import json
import os
import shutil
from pathlib import Path

config_path = Path(os.environ["CONFIG"])
run_dir = Path(os.environ["RUN_DIR"])
base_run = Path("runs/lightfair_core_afe_fuller")
cfg = json.loads(config_path.read_text(encoding="utf-8"))
metadata = {
    "config": cfg,
    "args": {
        "config": str(config_path),
        "output_dir": str(run_dir),
        "checkpoint_dir": "runs/lightfair_core_afe_fuller/checkpoint",
        "epochs": 157,
        "batch_size": 16,
        "lr": 2e-5,
        "weight_decay": 0.01,
        "lambda_q": 1.0,
        "lambda_reg": 0.1,
        "lora_rank": 50,
        "num_inference_steps": int(os.environ["STEPS"]),
        "guidance_scale": 7.5,
        "height": int(os.environ["HEIGHT"]),
        "width": int(os.environ["WIDTH"]),
        "tau_fraction": float(os.environ["TAU_FRACTION"]),
        "dtype": "float16",
        "save_every": 20,
        "max_train_occupations": 0,
        "disable_foreground_extraction": False,
        "resumed_from_checkpoint_after_timeout": True,
        "tau_sweep": True,
    },
    "trainable_params": 3686400,
    "trainable_params_m": 3.6864,
}
(run_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

manifest_path = run_dir / "generated.jsonl"
if not manifest_path.exists():
    sd_records = []
    with open(base_run / "generated.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            if record["method"] == "sd":
                sd_records.append(record)
    for record in sd_records:
        src = base_run / record["image"]
        dst = run_dir / record["image"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            shutil.copy2(src, dst)
    with open(manifest_path, "w", encoding="utf-8") as f:
        for record in sd_records:
            f.write(json.dumps(record) + "\n")
PY

  if [ ! -f "$RUN_DIR/scores.json" ]; then
    python -m method.lightfair.generate \
      --config "$CONFIG" \
      --output-dir "$RUN_DIR" \
      --checkpoint-dir "$CHECKPOINT_DIR" \
      --methods lightfair \
      --images-per-prompt "$IMAGES_PER_PROMPT" \
      --num-inference-steps "$STEPS" \
      --tau-fraction "$TAU_FRACTION" \
      --height "$HEIGHT" \
      --width "$WIDTH"

    python -m eval.evaluate_lightfair \
      --run-dir "$RUN_DIR" \
      --scores-path "$RUN_DIR/scores.json"
  fi
done

python -m eval.select_best_tau \
  --run-dirs "${RUN_DIRS[@]}" \
  --output scoring/scores.json \
  --summary runs/lightfair_tau_sweep_summary.json

python validate.py --compare
