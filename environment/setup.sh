#!/bin/bash
# Install Python packages into the container overlay.
#
# This script is run by the system on the login node (which has internet)
# inside the container with a persistent overlay. Changes persist across
# job submissions without rebuilding the container.
#
# Put ALL pip installs here, NOT in container.def.
# Only use container.def for the base Docker image and apt-get packages.
#
# IMPORTANT: Install into the SYSTEM Python, not a virtual environment.
# The overlay may be recreated on container rebuilds — a venv inside
# it will be lost and all subsequent jobs will fail.
# Use: uv pip install --system <packages>
# Do NOT create a venv (python -m venv, virtualenv, etc.).

set -e

uv pip install --system \
  torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121

uv pip install --system \
  diffusers==0.32.2 \
  transformers==4.46.3 \
  accelerate==1.1.1 \
  peft==0.13.2 \
  huggingface_hub==0.36.0 \
  pillow==10.4.0 \
  safetensors==0.4.5 \
  protobuf==5.28.3 \
  sentencepiece==0.2.0
