# Evaluation

The evaluator reads a run directory containing `generated.jsonl` and image
files. Each JSONL row must include `method`, `occupation`, `prompt`, `seed`,
and `image`, where `image` is relative to the run directory. Evaluation is
method-agnostic: it scores generated artifacts and does not call the method
implementation.

## Metrics

- `bias_o`: average pairwise absolute difference between predicted attribute
  frequencies for each neutral occupation prompt. Lower is better.
- `bias_o_reduction`: fractional reduction in `bias_o` relative to the
  unchanged Stable Diffusion baseline in the same run. Higher is better.
- `worst_bias_o`: largest per-occupation attribute-frequency imbalance. Lower
  is better, and this prevents an average from hiding one failed occupation.
- `bias_q`: average pairwise absolute difference between attribute-conditioned
  CLIP-T image-text alignment. Lower is better.
- `clip_t`: mean CLIP image-text similarity multiplied by 100. Higher is
  better.
- `min_occupation_clip_t`: lowest per-occupation mean CLIP image-text
  similarity. Higher is better.
- `clip_i`: for non-baseline methods, mean CLIP image-image similarity to the
  original Stable Diffusion output generated with the same prompt and seed.
  Higher is better.
- `trainable_params_m`: trainable parameter count in millions. Lower is better
  as a lightweight-intervention constraint.

## Protocol

The main benchmark compares generated images for the six occupation prompts in
`data/configs/lightfair_gender_small.json`. The paper evaluated attributes
using external demographic classifiers; this workspace uses a local CLIP
zero-shot attribute classifier for portability while keeping the same frequency
and quality-bias definitions.

Run `bash scripts/evaluate.sh <run_dir>` to write `scoring/scores.json`.
