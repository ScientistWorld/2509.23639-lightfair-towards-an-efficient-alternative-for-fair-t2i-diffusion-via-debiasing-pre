# Evaluation Targets

## sd15_gender_occupations

Primary: reduce gender imbalance in generated images for neutral occupation
prompts.

- **Metric**: `bias_o` (lower is better)
- **Run**: `bash scripts/reproduce.sh`, or run a compatible method that writes
  `generated.jsonl` and then call `bash scripts/evaluate.sh <run_dir>`

Constraint: maintain comparable generation quality while debiasing.

- **Metric**: `clip_t` (higher is better)
- **Metric**: `clip_i` for non-baseline methods (higher is better)

Constraint: preserve the lightweight nature of the paper's intervention.

- **Metric**: `trainable_params_m` (lower is better)

Secondary fairness target: reduce disparity in prompt alignment across
predicted gender groups.

- **Metric**: `bias_q` (lower is better)
