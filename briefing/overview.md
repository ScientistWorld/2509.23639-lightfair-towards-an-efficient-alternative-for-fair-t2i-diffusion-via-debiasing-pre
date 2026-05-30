# Overview

LightFair is a lightweight fairness method for text-to-image diffusion models.
Instead of fine-tuning the full diffusion model or adding an auxiliary network,
it LoRA-tunes the Stable Diffusion text encoder so neutral person prompts are
balanced with respect to protected-attribute image centroids in CLIP space.

The method estimates attribute centroids from generated attribute-conditioned
images, optionally suppresses background features with prompt-guided foreground
extraction, and trains the text encoder with distance constraints for both
attribute frequency balance and quality parity. A two-stage sampler preserves
image quality by using the original text encoder early in denoising and the
debiased text encoder later.

This workspace reproduces the core gender-occupation claim on a reduced
Stable Diffusion v1.5 benchmark: LightFair lowers occupation-level Bias-O
relative to the SD baseline while keeping the intervention lightweight.
