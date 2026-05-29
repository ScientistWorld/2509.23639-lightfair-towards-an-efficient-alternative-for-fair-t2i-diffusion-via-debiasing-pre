# Progress

## What Works

- Read the LightFair paper and confirmed the official GitHub release currently
  contains only README/assets, so the reproduction uses an independent
  implementation from the paper.
- Implemented LightFair's text-encoder LoRA training objective: equalized odds,
  equalized quality, and centroid regularization losses over CLIP embeddings.
- Implemented two-stage generation that uses the original text encoder early in
  denoising and the debiased LoRA text encoder later.
- Implemented a method-agnostic evaluator over generated image manifests.

## Results

- Job `001c6555-e79` completed the one-epoch LightFair training step and saved
  a LoRA checkpoint. The run produced a training loss of `0.1162`, confirming
  that the text-encoder LoRA objective executes inside the container.
- The same job generated the baseline SD image, then failed during LightFair
  generation because Diffusers' callback path supplied prompt embeddings with
  an inconsistent classifier-free-guidance batch shape.
- Patched two-stage generation to run the denoising loop explicitly and switch
  from original to debiased text embeddings at the LightFair cutoff.
- Job `f8a60740-b7b` completed the corrected smoke pipeline end-to-end. It
  wrote `runs/lightfair_smoke/generated.jsonl` and produced one-image smoke
  metrics; the smoke `scores.json` was removed so the next benchmark can write
  the reference-aligned experiment name.

## Remaining

- Run a scaled core benchmark on the six occupation prompts and compare Bias-O,
  Bias-Q, CLIP-T, CLIP-I, and trainable parameter count against the paper.
- If the scaled benchmark supports the central fairness/quality claim, update
  `scores.json`, `EXPERIMENTS.md`, `TARGETS.md`, `CONSTRAINTS.md`, and
  `DIRECTION.md`.

## Issues

- The paper's official code repository has no runnable source code or
  requirements yet.
- Job `001c6555-e79` exposed a runtime bug in the first callback-based
  two-stage sampler. The replacement sampler keeps the same LightFair switch
  rule while constructing the conditional and unconditional guidance batches
  directly.

## Deviations from Paper

- Evaluation classifier: the paper used Facenet/FairFace-style gender/race
  classifiers. This workspace uses a local CLIP zero-shot classifier for
  portability because no released classifier artifact is provided by the paper.
  The metric definitions remain the same.
- Current submitted run is intentionally scaled down to smoke-test the actual
  LightFair procedure: 1 epoch, batch size 1, one prompt, 2 denoising steps, and
  256px images. This can only support `method_runs`, not `core_claim`.
- The next submitted run remains scaled relative to the paper's 160 epochs,
  batch size 50, 512px images, and 30 denoising steps, but uses the full six
  occupation prompt set with more samples so the central fairness/quality
  tradeoff can be evaluated.
