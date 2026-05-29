# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-05-29 01:08] - method_runs
- Implemented LightFair's text-encoder LoRA training objective with equalized-odds, equalized-quality, and centroid regularization losses.
- Completed a smoke run that trained the LoRA adapter, generated SD and LightFair images, and evaluated the output manifest end-to-end.

### [2026-05-29 01:18] - core_claim
- Ran the six-occupation gender debiasing benchmark with SD v1.5 and LightFair.
- Reproduced the central claim at reduced scale: LightFair improved Bias-O from 0.500 to 0.417, improved Bias-Q from 1.323 to 0.657, preserved CLIP-T, and used 3.6864M trainable parameters.
- `python validate.py --compare` passes, including scoring structure, evaluation separation, and shared-path checks.

### [2026-05-29 01:32] - method_runs
- Continuation audit reset the active milestone to `method_runs`.
- Found that the previous implementation omitted LightFair's Adaptive Foreground Extraction step before CLIP image centroid computation.
- Added CLIP patch/text cross-attention foreground highlighting to the training path; a new benchmark run is required before restoring `core_claim`.

## Stop Justification
- Not stopped. A new GPU job is being submitted to regenerate the core benchmark after the AFE fix.
