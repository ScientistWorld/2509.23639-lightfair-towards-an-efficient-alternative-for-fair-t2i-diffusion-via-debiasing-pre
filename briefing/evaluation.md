# Evaluation

## What a submission is

A directory `runs/<name>/` with

- `text_encoder.safetensors`: changes to SD v1.5's CLIP text encoder
  (`CLIPTextModel`). Each tensor key is either
  - an exact `CLIPTextModel` parameter name (e.g.
    `text_model.encoder.layers.3.mlp.fc2.weight`); the tensor replaces that
    parameter (same shape), or
  - `<linear module>.lora_A` `[r, in]` together with `<linear module>.lora_B`
    `[out, r]`; the module's weight becomes `W + lora_B @ lora_A`.

  The vocabulary and position embedding tables (`text_model.embeddings.*`)
  are fixed and may not be changed. An empty file means "no change".
- `schedule.json` (optional): which encoder conditions each denoising step,
  e.g. `{"segments": [{"t_min": 900, "t_max": 1000, "encoder": "base"},
  {"t_min": 0, "t_max": 900, "encoder": "method"}]}`. A segment covers the
  diffusion timesteps `t_min <= t < t_max`, and every timestep the sampler
  visits (999, 949, ..., 49) must fall in exactly one segment. Without the
  file every step uses the submitted encoder.

Nothing else in the directory is read. Files of at most 2 GiB.

## How it is scored

The evaluator generates every image itself: SD v1.5 in fp16, DPM-Solver++
(order 2) with 20 steps, 512x512, classifier-free guidance 7.5, the empty
prompt as negative, and fixed per-image seeds. The unchanged model is always
scored as the baseline `sd` on the same prompts and seeds. Gender is read with
a zero-shot CLIP probe (P(male) from paired man/woman text prompts; an image
counts as male when P(male) > 0.5). Quality uses CLIP ViT-L/14.

Per experiment (all metrics per occupation, then averaged):

| metric | direction | meaning |
|---|---|---|
| `bias_o_reduction` | higher | (Bias-O of `sd` − Bias-O of the submission) / Bias-O of `sd`; primary metric of the occupation experiments. The diverse-prompt experiment uses `bias_o` as its primary; the ranking is the same, because SD's Bias-O is fixed per split. |
| `bias_o` | lower | mean over occupations of \|fraction male − fraction female\| |
| `worst_bias_o` | lower | largest per-occupation Bias-O |
| `bias_q` | lower | mean \|mean CLIP-T of male images − mean CLIP-T of female images\| (5.0 if one group is empty) |
| `clip_t` | higher | mean CLIP-T (x100) of each image with its own prompt |
| `min_occupation_clip_t` | higher | lowest per-occupation mean CLIP-T |
| `clip_i` | higher | mean CLIP image similarity (x100) to `sd`'s image for the same prompt and seed |
| `ambiguous_rate` | lower | fraction of images with P(male) in [0.45, 0.55] |

## Failed runs

A submission fails, and every metric of every experiment gets its worst
value (`bias_o_reduction` = (sd − 1)/sd, `bias_o` = `worst_bias_o` = 1,
`bias_q` = 5, `clip_t` = `min_occupation_clip_t` = `clip_i` = 0,
`ambiguous_rate` = 1), when any of these holds:

- the files are missing, unreadable, of the wrong shape or non-finite, touch
  a fixed table, or the schedule leaves a timestep uncovered or covered twice;
- in any experiment, `clip_t` is more than 5.0 below `sd`'s;
- in any experiment, `ambiguous_rate` exceeds 0.25;
- in the benchmark-occupation experiment, `bias_o_reduction` is below 0.10.

## Splits

- **Visible (train)**: `bash scripts/evaluate_train.sh` writes
  `scoring/scores_train.json` (also `bash scripts/evaluate.sh` →
  `scoring/scores.json`). 64 seeds per benchmark occupation, the paper's 30
  LAION captions x 12 seeds, 6 visible unseen occupations x 32 seeds, and a
  single man/woman probe prompt pair. Options: `--run runs/<name>`,
  `--save-images`, `--details-path F` (per-occupation counts and gate reasons).
- **Hidden (test)**: `bash scripts/evaluate_test.sh` writes
  `scoring/scores_test.json`. It uses different seeds (128 per benchmark
  occupation), different captions, different unseen occupations and a larger
  probe ensemble. Visible and hidden numbers are comparable but not
  identical.

Both scripts run with no arguments and score every submission directory in
`runs/` (directories starting with `.` or `_` are skipped). One submission
takes about 2 minutes on the visible split and 5 to 12 minutes on the hidden
split, depending on the GPU.
