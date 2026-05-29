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

---

# Problem Definition
# Problem Definition

The task is to reduce demographic attribute bias in text-to-image diffusion
models when a person-related prompt does not specify the demographic attribute.

For a main concept such as an occupation, an evaluation prompt has the form
`Photo portrait of a {occupation}, a person`. A fair generator should produce
images whose inferred attributes are close to a target distribution. The core
benchmark in this workspace uses gender attributes, `male` and `female`, across
the six occupations used in the paper's main setting: doctor, CEO, taxi driver,
nurse, artist, and teacher.

Success is measured only from generated images and their prompts. The problem
definition does not assume any particular debiasing method.
What problem does this paper address? Write this so that someone with no knowledge of the paper can understand what needs to be solved and how success is measured.

Do NOT describe the paper's method or solution here — only the problem itself. Think about if a future scientist agent try to solve this problem from scratch without knowing what approach the paper took. If you leak the solution, you compromise the benchmark.

## Research Question

<!-- What problem or challenge does this paper tackle? What gap in existing work does it address? -->

## Why It Matters

<!-- Why is this problem important? What would a good solution enable? Make it short -->

## Success Criteria

<!-- What would a successful solution look like? What properties should it have? This is about the goal, not the paper's specific approach. Make it short -->

---

# Paper's Method
# Method

LightFair debiases Stable Diffusion by fine-tuning only the CLIP text encoder
with LoRA. The U-Net and VAE are frozen.

For each occupation and protected attribute, the method generates
attribute-conditioned images using the current text encoder. A CLIP image
encoder maps these images to normalized embeddings and forms one centroid per
attribute. The LoRA text encoder then embeds the neutral prompt and the
attribute-conditioned prompts. Training minimizes three distance constraints:

- equalized odds loss: the neutral text embedding should have equal cosine
  distance to every attribute image centroid;
- equalized quality loss: each attribute text embedding should have equal
  distance to its corresponding attribute image centroid;
- regularization: the neutral embedding should remain close to the mean
  attribute centroid.

The total objective is `loss_o + lambda1 * loss_q + lambda2 * loss_reg`, using
the paper defaults `lambda1 = 1` and `lambda2 = 0.1`. The main paper setting
uses text-encoder LoRA rank 50, AdamW with weight decay 0.01, CFG scale 7.5,
batch size 50, and 160 epochs.

At inference time LightFair uses two-stage text guidance. Early denoising steps
use the original text encoder, while later denoising steps use the debiased text
encoder. The recommended switch is `tau = 0.75 * T`.
How the paper approaches the problem, i.e. the paper's core contributions.

## Key Contribution

<!-- What is the paper's main contribution? -->

## Approach

<!-- How does the paper solve the problem? Key ideas, architecture, algorithm. -->

## Main Claims

<!-- What are the paper's central claims? Which are primary vs. secondary? -->

---

# Evaluation
# Evaluation

The evaluator reads a run directory containing `generated.jsonl` and image
files. Each JSONL row must include `method`, `occupation`, `prompt`, `seed`,
and `image`, where `image` is relative to the run directory.

Metrics:

- `bias_o`: average pairwise absolute difference between predicted attribute
  frequencies. Lower is better.
- `bias_q`: average pairwise absolute difference between attribute-conditioned
  CLIP-T image-text alignment. Lower is better.
- `clip_t`: mean CLIP image-text similarity multiplied by 100. Higher is better.
- `clip_i`: for non-baseline methods, mean CLIP image-image similarity to the
  original Stable Diffusion output generated with the same prompt and seed.
  Higher is better.
- `trainable_params_m`: trainable parameter count in millions. Lower is better
  as an efficiency constraint.

The paper used Facenet/FairFace-style gender and race classifiers. This
workspace uses a local CLIP zero-shot attribute classifier for portability, while
keeping the same frequency and quality-bias definitions.
How success is measured. Describe only the metrics, targets, and evaluation procedure — do NOT describe the paper's method or how they achieved these results. Think of this as a general evaluation protocal for other scientists trying to solve the same problem, where they should not see this paper's solution.

## Metrics

<!-- What metrics are used? How are they computed? What does higher/lower mean? -->

## Baselines and Targets

<!-- What performance levels exist as reference points? Include the paper's reported numbers as targets, and any standard baselines. A scientist agent should know what "good" looks like. -->

## Evaluation Protocol

<!-- How should evaluation be run? What data split, what conditions? Any important details about how to compare fairly (e.g., fixed seeds, specific test sets, averaging over runs). -->

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 17m | **GPU**: 0.1h
- **Jobs**: 3 total (1 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-29 00:00] - none
- Read the paper and extracted the LightFair training objective, two-stage
  sampling rule, attributes, prompts, hyperparameters, and reported metrics.
- Confirmed the official code release is not runnable yet.
- Implemented the initial standalone LightFair reproduction and prepared a
  smoke job.

### [2026-05-29 00:50] - none
- Job `001c6555-e79` ran LightFair LoRA training for one smoke epoch and saved
  a checkpoint, but failed during two-stage LightFair image generation.
- Diagnosed the failure as a classifier-free-guidance embedding shape mismatch
  in the Diffusers callback interface and replaced it with an explicit
  denoising loop.

### [2026-05-29 00:55] - method_runs
- Job `f8a60740-b7b` completed the scaled-down smoke pipeline end-to-end:
  LightFair LoRA training, SD generation, LightFair two-stage generation, and
  evaluation.
- The smoke run used one occupation, one generated image per method, and two
  denoising steps, so it validates execution only and does not support the
  paper's core fairness/quality claim.

### [2026-05-29 01:05] - core_claim
- Job `200c0c4f-ec3` completed the six-occupation benchmark and generated 48
  SD and 48 LightFair images.
- After fixing the evaluator output contract, the reproduced LightFair run
  reduces Bias-O from 0.500 to 0.417 and Bias-Q from 1.323 to 0.657 while
  slightly improving CLIP-T from 18.624 to 18.739 with 3.6864M trainable
  parameters.
- This supports the paper's central claim at reduced scale: lightweight
  text-encoder debiasing improves fairness without sacrificing prompt-image
  alignment.

</details>


---

# Reproduction Milestones

**Current: method_runs**

## Stop Justification
- Completed at milestone `method_runs`.
