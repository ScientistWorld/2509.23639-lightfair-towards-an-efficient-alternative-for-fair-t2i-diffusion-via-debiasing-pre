#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: ~8 GB
# Estimated disk usage after extraction: ~8 GB
#
# This portability script writes to workspace-local paths so a future user with
# only this repository can repopulate all required resources.

set -euo pipefail

cd "$(dirname "$0")/.."

mkdir -p data/downloads

if [ ! -e data/downloads/sd-v1-5/unet/diffusion_pytorch_model.fp16.safetensors ]; then
  uvx --from huggingface_hub hf download runwayml/stable-diffusion-v1-5 \
    --include "model_index.json" "scheduler/*" "tokenizer/*" "text_encoder/*fp16.safetensors" \
    --include "unet/*fp16.safetensors" "vae/*fp16.safetensors" "feature_extractor/*" \
    --exclude "*.bin" "*.ckpt" "*non_ema*" "*.onnx" "*.msgpack" \
    --local-dir data/downloads/sd-v1-5
fi

if [ ! -e data/downloads/clip-vit-large-patch14/config.json ]; then
  uvx --from huggingface_hub hf download openai/clip-vit-large-patch14 \
    --local-dir data/downloads/clip-vit-large-patch14
fi
