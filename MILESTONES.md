# Reproduction Milestones

**Current: core_claim**

<!-- Milestone levels (update "Current" above as you progress):
  none             — just started, no meaningful progress yet
  method_runs      — the paper's method executes end-to-end without errors
  core_claim       — minimum experiment supports the paper's central claim
  core_claim_plus  — core claim reproduced on additional settings
  secondary_claims — secondary results or contributions reproduced
  majority         — more than half of reported results reproduced
  near_complete    — most results reproduced, only minor gaps remain
  full             — all reported results reproduced
-->

## Progress Log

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

## Stop Justification
- Completed at milestone `core_claim`.
