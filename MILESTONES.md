# Reproduction Milestones

**Current: none**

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

## Stop Justification
- Not stopped.
