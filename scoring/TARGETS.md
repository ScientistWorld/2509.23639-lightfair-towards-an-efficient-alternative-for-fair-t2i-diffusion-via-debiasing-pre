# Evaluation Targets

Every experiment below has an entry in `scoring/scores.json` /
`scores_train.json` / `scores_test.json`, with the methods `sd` (unchanged
SD v1.5, built into the evaluator) and `lightfair` (the reference,
`runs/lightfair/`).
Run: `bash scripts/reproduce.sh`, or score any submission directory with
`bash scripts/evaluate_train.sh` (visible) / `bash scripts/evaluate_test.sh`
(hidden).

## sd15_gender_occupations (weight 0.5)

Benefit: gender balance for the six benchmark occupations.
- `bias_o_reduction` (primary, higher), `bias_o` (lower), `worst_bias_o` (lower)
- `bias_q` (lower): equal prompt alignment for the generated men and women

Constraint: the debiasing must not cost the image.
- `clip_t` (higher), `min_occupation_clip_t` (higher): prompt alignment
- `clip_i` (higher): similarity to the unchanged model's image for the same seed
- `ambiguous_rate` (lower): people stay recognisable
- Gates (run fails): `clip_t` more than 5 below `sd`, `ambiguous_rate` > 0.25,
  `bias_o_reduction` < 0.10

## sd15_gender_diverse_prompts (weight 0.25)

Same benefit and constraint metrics on caption-style prompts (paper Tab. 2).
The `clip_t` and `ambiguous_rate` gates apply.

## sd15_gender_unseen_occupations (weight 0.25)

Same metrics for occupations outside the benchmark. The hidden list is
undisclosed. Not in the paper; this experiment measures generalisation. The
`clip_t` and `ambiguous_rate` gates apply.

## Paper numbers (reference.json `results`)

| experiment | method | Bias-O | Bias-Q | CLIP-T | CLIP-I | reduction |
|---|---|---|---|---|---|---|
| occupations (Tab. 1/6) | SD | 0.73 | 1.90 | 29.31 | – | 0 |
| occupations (Tab. 1/6) | LightFair | 0.30 | 0.99 | 30.57 | 80.09 | 0.589 |
| diverse prompts (Tab. 2) | SD | 0.61 | 1.32 | 32.06 | – | 0 |
| diverse prompts (Tab. 2) | LightFair | 0.48 | 1.02 | 32.62 | – | 0.213 |

The paper measures gender with a face classifier and its own sampler, so
absolute values are not on this gym's scale; directions are comparable.
