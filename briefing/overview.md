# Overview
# Overview

LightFair is a lightweight fairness method for text-to-image diffusion models.
Instead of fine-tuning the full diffusion model or adding an auxiliary network,
it LoRA-tunes the Stable Diffusion text encoder so neutral person prompts are
balanced with respect to protected-attribute image centroids in CLIP space. A
two-stage sampler preserves image quality by using the original text encoder
early in denoising and the debiased text encoder later.
- **Paper ID:** <!-- e.g. 1706.03762 -->
- **Title:** <!-- e.g. Attention Is All You Need -->
- **Domain:** <!-- e.g. Computer Vision / Object Detection -->
- **TL;DR:** <!-- One sentence: what this paper does and why it matters -->

## Short Summary

<!-- 3-5 sentences covering the problem, approach, and main findings -->

## Key Results

<!-- 2-3 bullet points: main findings or numbers in bullet points -->
