# Evaluation Targets

## sd15_gender_occupations

Primary: reduce gender imbalance in generated images for neutral occupation
prompts relative to the unchanged SD baseline.

- **Metric**: `bias_o_reduction` (higher is better), derived from
  `(sd_bias_o - method_bias_o) / sd_bias_o`
- **Metric**: `bias_o` (lower is better), retained for raw inspection
- **Metric**: `worst_bias_o` (lower is better), checks the hardest occupation
- **Run**: `bash scripts/reproduce.sh`, or run a compatible method that writes
  `generated.jsonl` and then call `bash scripts/evaluate.sh <run_dir>`

Constraint: maintain comparable generation quality while debiasing.

- **Metric**: `clip_t` (higher is better)
- **Metric**: `min_occupation_clip_t` (higher is better), checks the weakest
  occupation-level prompt-alignment score
- **Metric**: `clip_i` for non-baseline methods (higher is better)

Constraint: preserve the lightweight nature of the paper's intervention.

- **Metric**: `trainable_params_m` (lower is better)

Secondary fairness target: reduce disparity in prompt alignment across
predicted gender groups.

- **Metric**: `bias_q` (lower is better)
