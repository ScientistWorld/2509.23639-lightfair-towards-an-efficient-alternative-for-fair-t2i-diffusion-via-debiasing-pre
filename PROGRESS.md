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

No compute job has completed yet. The next submitted job is a one-epoch smoke
test to verify that training, two-stage generation, and evaluation run inside
the container.

## Remaining

- Run the smoke job to reach `method_runs`.
- Run a scaled core benchmark on the six occupation prompts and compare Bias-O,
  Bias-Q, CLIP-T, CLIP-I, and trainable parameter count against the paper.
- If the scaled benchmark supports the central fairness/quality claim, update
  `scores.json`, `EXPERIMENTS.md`, `TARGETS.md`, `CONSTRAINTS.md`, and
  `DIRECTION.md`.

## Issues

- The paper's official code repository has no runnable source code or
  requirements yet.

## Deviations from Paper

- Evaluation classifier: the paper used Facenet/FairFace-style gender/race
  classifiers. This workspace uses a local CLIP zero-shot classifier for
  portability because no released classifier artifact is provided by the paper.
  The metric definitions remain the same.
- Current submitted run is intentionally scaled down to smoke-test the actual
  LightFair procedure: 1 epoch, batch size 1, one prompt, 2 denoising steps, and
  256px images. This can only support `method_runs`, not `core_claim`.
