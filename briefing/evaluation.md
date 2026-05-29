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
