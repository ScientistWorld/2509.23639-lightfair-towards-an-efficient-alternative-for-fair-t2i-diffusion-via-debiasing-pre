# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-05-29 01:08] - method_runs
- Implemented LightFair's text-encoder LoRA training objective with equalized-odds, equalized-quality, and centroid regularization losses.
- Completed a smoke run that trained the LoRA adapter, generated SD and LightFair images, and evaluated the output manifest end-to-end.

### [2026-05-29 01:18] - core_claim
- Ran the six-occupation gender debiasing benchmark with SD v1.5 and LightFair.
- Reproduced the central claim at reduced scale: LightFair improved Bias-O from 0.500 to 0.417, improved Bias-Q from 1.323 to 0.657, preserved CLIP-T, and used 3.6864M trainable parameters.
- `python validate.py --compare` passes, including scoring structure, evaluation separation, and shared-path checks.

## Stop Justification
- Completed at milestone `core_claim`.
- Higher milestones would require broader coverage across more attributes, more prompts, or closer-to-paper image counts and training scale.
