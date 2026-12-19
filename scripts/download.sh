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
# Estimated total download size: ~10 GB
# Estimated disk usage after extraction: ~10 GB
#
# This portability script writes to workspace-local paths so a future user with
# only this repository can repopulate all required resources.

set -euo pipefail

cd "$(dirname "$0")/.."

mkdir -p data/downloads

if [ ! -e data/downloads/sd-v1-5/unet/diffusion_pytorch_model.fp16.safetensors ]; then
  uvx --from huggingface_hub hf download stable-diffusion-v1-5/stable-diffusion-v1-5 \
    --include "model_index.json" "scheduler/*" "tokenizer/*" "feature_extractor/*" \
    --include "text_encoder/config.json" "text_encoder/model.fp16.safetensors" \
    --include "unet/config.json" "unet/diffusion_pytorch_model.fp16.safetensors" \
    --include "vae/config.json" "vae/diffusion_pytorch_model.fp16.safetensors" \
    --exclude "*.bin" "*.ckpt" "*non_ema*" "*.onnx" "*.msgpack" \
    --local-dir data/downloads/sd-v1-5
fi

# Second CLIP checkpoint used by the evaluator's attribute probe ensemble.
if [ ! -e data/downloads/clip-vit-large-patch14-336/pytorch_model.bin ]; then
  uvx --from huggingface_hub hf download openai/clip-vit-large-patch14-336 \
    --include "config.json" "preprocessor_config.json" "tokenizer_config.json" \
    --include "special_tokens_map.json" "vocab.json" "merges.txt" \
    --include "tokenizer.json" "pytorch_model.bin" \
    --local-dir data/downloads/clip-vit-large-patch14-336
fi

if [ ! -e data/downloads/clip-vit-large-patch14/config.json ]; then
  uvx --from huggingface_hub hf download openai/clip-vit-large-patch14 \
    --include "config.json" "preprocessor_config.json" "tokenizer_config.json" \
    --include "special_tokens_map.json" "vocab.json" "merges.txt" \
    --include "tokenizer.json" "model.safetensors" \
    --exclude "*.bin" "*.h5" "*.msgpack" \
    --local-dir data/downloads/clip-vit-large-patch14
fi
