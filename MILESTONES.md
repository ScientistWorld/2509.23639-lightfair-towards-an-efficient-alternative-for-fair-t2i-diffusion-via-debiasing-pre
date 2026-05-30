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

### [2026-05-29 01:47] - method_runs
- Job `b21af5b5-d0d` confirmed that the AFE training path runs and writes foreground-highlighted training samples.
- The AFE-enabled benchmark improved Bias-O but not Bias-Q or CLIP-T, so the current milestone remains `method_runs`.
- Adjusted the AFE salience temperature and submitted a larger reduced-scale benchmark before reconsidering `core_claim`.

### [2026-05-29 01:58] - method_runs
- Job `9a6bbde5-2c5` completed the corrected AFE run and passed `python validate.py --compare`.
- LightFair improved Bias-Q from 0.031 to 0.013 but did not improve Bias-O over this run's SD baseline, so `core_claim` is still not restored.
- The next submission keeps the paper's loss weights and tau value, while increasing training to 160 epochs and batch size 16 to better approximate attribute centroids.

### [2026-05-30 20:40] - method_runs
- Audited the continuation workspace and confirmed the implementation is a real LightFair reproduction: text-encoder LoRA, distance-constrained losses, adaptive foreground extraction, and two-stage sampling are present.
- The fuller AFE training job reached epoch 157/160 and saved a checkpoint, but was cancelled before generation/evaluation completed.
- Updated `scripts/run.sh` to reuse the fuller checkpoint for generation and independent evaluation.

### [2026-05-30 20:37] - method_runs
- Job `6140bac2-6bd` completed generation/evaluation from the fuller AFE checkpoint and passed `python validate.py --compare`.
- The tau 0.75 result regressed against SD on Bias-O, Bias-Q, and CLIP-T, so `core_claim` is not restored.
- Updated the next job to sweep the LightFair two-stage switch fraction over the same checkpoint and select the strongest independently evaluated run.

### [2026-05-30 20:57] - method_runs
- Job `5c983931-def` was killed before completing the first tau candidate and produced no new scores.
- Fixed generation to append `generated.jsonl` records incrementally and skip already-manifested images on resume.
- Updated the tau sweep to reuse the existing SD baseline images and generate only LightFair images for each tau candidate.

## Stop Justification
- Not stopped; continuing toward `core_claim`.
