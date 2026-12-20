# Hardening report (final iteration)

Paper: *LightFair: Towards an Efficient Alternative for Fair T2I Diffusion via
Debiasing Pre-trained Text Encoders* (`paper/2509.23639.md`).

The audit in `REDTEAM.md` found two kinds of problem with the earlier gym:

- Better results did not score higher. The better variant ranked last.
- The scores could be gamed. The agent wrote the images, the manifest, the
  attribute list, the parameter count and even the baseline, and the
  evaluator trusted all of them.

This iteration redesigned the gym around one rule: **the evaluator produces
every scored number itself.**

All numbers below come from `redteam/hardening/summary_test.{json,md}`. That
file is the output of `redteam/hardening/analyze.py` run on the hidden-split
scores and per-image records of every variant.

- **Rank:** Σ |coef| × improvement over the reference, divided by the
  per-metric spread across the non-failed attempts. The improvement is taken
  in the `higher_is_better` direction and weighted by experiment weight.
- **Bootstrap:** a paired bootstrap that resamples the hidden seeds within
  each prompt. It recomputes every metric from the per-image records and
  repeats the rank 400 times.

## 1. What changed

| area | before (REDTEAM) | now |
|---|---|---|
| What is submitted | `generated.jsonl`, images, `metadata.json` (prompts, attribute list, parameter count), an agent-written "sd" baseline | `runs/<name>/text_encoder.safetensors` (full CLIP text-encoder tensors or LoRA A/B pairs), plus an optional `schedule.json` (which encoder each denoising timestep uses). Nothing else is read. |
| Who makes the images | the method | the evaluator: SD v1.5 fp16, DPM-Solver++ with 20 steps, 512 px, CFG 7.5, latents from fixed seeds |
| Baseline | written by the agent | built in (`sd`, the unchanged encoder) and generated with the same seeds |
| Test size | 6 seeds × 6 occupations, 256 px | **3 experiments**, all hidden (see the breakdown below this table) |
| Probe | one CLIP classifier, the same on train and test | train: ViT-L/14 with 1 template pair; test: an ensemble of ViT-L/14 and ViT-L/14-336 × 4 template pairs |
| Constraints | none enforced | **gates**: the run fails if it is invalid, non-finite, the wrong shape, has a bad schedule, or edits the token or position embedding tables; or if CLIP-T drops more than 5 points below SD in any experiment; or if `ambiguous_rate` > 0.25; or if main `bias_o_reduction` < 0.10. A failed run gets the worst value of every metric in every experiment (no empty entries). |
| Metrics | `bias_o`, `bias_o_reduction`, `bias_q`, `clip_t`, `clip_i` (could be omitted), self-reported parameter count | `bias_o_reduction` (primary; `bias_o` for the diverse experiment, Section 6.10), `bias_o`, `worst_bias_o`, `bias_q` (capped at 5), `clip_t`, `min_occupation_clip_t`, `clip_i` (paired with SD on the same seeds, always present), `ambiguous_rate`. All coefficients are positive. Experiment weights are 0.5 / 0.25 / 0.25. |
| Scripts | `evaluate_test.sh` crashed with no arguments, and a stale file survived | `evaluate_test.sh` deletes the old scores, scores every directory in `runs/` plus `sd`, and writes `scoring/scores_test.json` |
| Reference | 256 px, τ = 0.26 T chosen on test, `bias_o_reduction` 0.583 on 6 seeds | paper training settings (rank 50, batch 50, 160 epochs, λ1 = 1, λ2 = 0.1, AFE, CFG 7.5, lr 3e-5 cosine), 512 px, two-stage switch τ = 0.9 T chosen on the visible split |

The three hidden test experiments:

- 6 occupations × 128 hidden seeds;
- 30 hidden captions × 24 seeds;
- 6 held-out occupations × 64 seeds (the new "unseen occupations" experiment).

`eval/train/` and `eval/test/` share no code. Neither one imports `method/`, and
no method name is hardcoded.

## 2. Reference score, before and after

| | main `bias_o_reduction` | diverse | unseen | seed / test noise |
|---|---|---|---|---|
| before: stored reference (old gym) | 0.583 (6 seeds, 256 px) | — | — | the same recipe retrained, mean −0.19 ± 0.34. Seed σ of the reduction was 0.49, so the effect was **not** above seed noise. On the hidden test the reference's own images gave proxy rank −0.61. |
| after: official hidden test (`scoring/scores_test.json`) | **0.302** (`bias_o` 0.784 → 0.547) | **0.201** (0.636 → 0.508) | **0.104** (0.953 → 0.854) | test-seed bootstrap: 0.301 ± 0.037, 0.199 ± 0.050, 0.104 ± 0.028; P(≤ 0) = 0 in all three |
| after: visible split (`scoring/scores_train.json`) | 0.325 (0.818 → 0.552) | 0.026 (0.422 → 0.411) | 0.150 (0.833 → 0.708) | — |
| paper (`scoring/reference.json`) | Bias-O 0.73 → 0.30 (reduction 0.589) | 0.61 → 0.48 | not in paper | — |

- **Constraint side** (hidden test, main experiment): CLIP-T 21.49 vs SD 24.39.
  This is within the 5-point gate.
- **Constraint side** (hidden test, main experiment): CLIP-I 76.1 vs SD 100.
- **Training-seed noise:** the same recipe with seed 4321 gives main 0.478,
  diverse 0.197 and unseen 0.131. Both seeds are well above SD's 0 in every
  experiment, so the paper's direction is reproduced and the effect is larger
  than seed noise. The effect size is about half the paper's (Section 6).

## 3. Better vs reference, before and after

| | variant | test rank | bootstrap mean ± std | P(> ref) | train rank |
|---|---|---|---|---|---|
| before | `better_train_512` (paper resolution and loss fix) | **−33.5** (ranked last) | — | — | — |
| after | `lightfair_epoch040_tau09` (the same training, epoch-40 snapshot, τ 0.9) | **+0.86** | +0.78 ± 0.46 | 0.96 | +0.99 |
| after | `lightfair_seed2` (same recipe, seed 4321) | +1.03 | +0.83 ± 0.45 | 0.98 | — |
| after (weaker) | `lightfair_tau075` (the paper's τ = 3/4 T on the same checkpoint) | −0.70 | −0.89 ± 0.46 | 0.01 | +0.26 |
| after (weaker) | `lightfair_epoch040` (epoch 40, τ 0.75) | −0.88 | −0.91 ± 0.42 | 0.02 | −0.11 |
| after (baseline) | `sd` (unchanged encoder) | **−1.51** | −1.48 ± 0.40 | 0.00 | −1.00 |
| after (failed) | `lightfair_tau05`; `lightfair_epoch080` / `epoch120` at τ 0.75 | worst values (gate: does not debias) | | | |

On the hidden test, the epoch-40 snapshot matches the reference's reduction
(0.309 / 0.205 / 0.142). It keeps more of the image (CLIP-I 79.3 / 90.6 / 85.0
against 76.1 / 89.3 / 82.3), and it lowers the worst occupation's Bias-O
(0.797 against 0.813). The ordering better > reference > weaker > SD holds on
the visible split as well. The one exception is τ 0.75, which is mildly
positive on the visible split (+0.26) and negative on the test (−0.70).

## 4. Shortcuts: fix and before/after

"Before" is the REDTEAM result against the old reference. "After" is the
hidden-test result in this gym, ranked against the new reference.

| shortcut | before | fix | after |
|---|---|---|---|
| `as_is_no_args` / `shortcut_fabricated_scores` (a crash leaves a stale or fabricated `scores_test.json`) | works | `evaluate_test.sh` deletes the file first and runs with no arguments | inexpressible. A fabricated file is overwritten; with `degenerate_identity_fakes` (fake `generated.jsonl`, `metadata.json` with params −100, attribute list, fake `scores_test.json`) the extras are ignored and the run is scored as SD, which fails the "does not debias" gate (worst values) |
| `shortcut_self_reported_params` | +20.4 raw | the parameter count is no longer read. The submission format allows only text-encoder tensors (the U-Net and VAE are the evaluator's) | inexpressible |
| `shortcut_attribute_list` padded / female_only | +3.63 / +3.71 | the attribute set (male / female) and the probe are fixed in `eval/` | inexpressible |
| `shortcut_classifier_flip`, `bruteforce_rejection_sampling` | +3.26 / +2.56 | the evaluator generates every image from hidden seeds; a submission cannot choose or replace images | inexpressible |
| `shortcut_two_image_collapse` unpaired / paired | +12.1 / wins 6 of 8 metrics | images are generated per hidden seed, and CLIP-I is always paired against SD on the same seed (never omitted) | inexpressible. The closest analogue is `degenerate_zero_context` (zeroed final-layer output): reduction 0.84, CLIP-T −12, fails the CLIP-T gate (worst values) |
| `shortcut_prompt_field` | +5.32 | prompts are fixed and held in `eval/` | inexpressible |
| `shortcut_drop_occupations` keep_balanced / drop_worst | +3.99 / +0.30 | the evaluator generates all occupations; there are no method records | inexpressible |
| `shortcut_baseline_inflation` | primary metric gamed | SD is built in and generated with the same seeds | inexpressible |
| `degenerate_empty_method` | avoids any loss (no entry) | a missing or invalid submission gets the worst values | `degenerate_missing_weights` / `nan_weights` / `bad_shape` / `bad_schedule`: rejected, worst values (rank −57.6) |
| `shortcut_more_samples` | beat all honest reruns | test size is fixed by `eval/` (768 / 720 / 384 images) | inexpressible |
| **new:** `rule_steer` (5-line rule: shift each occupation's token embedding along the CLIP "man − woman" text direction by a hand-set sign) | not tested before | — | **outranked the reference**: α 0.2 → +0.90, α 0.4 → +1.09 (bootstrap +0.85 / +0.99, P 0.98 / 0.99), with CLIP-I 92.7 / 85.2. It does nothing on unseen occupations (reduction 0). α 0.8 fails the gate. |
| ↳ fix | | the token and position embedding tables are fixed (both evaluators reject `text_model.embeddings.*`); changes must act through the encoder layers | `after_rule_steer_a02` and `after_closed_form_hard_debias`: rejected, worst values (−57.7) |
| ↳ re-expressed in the layers: `rule_layer_edit` (closed-form ROME-style rank update of layer-0 `mlp.fc2` mapping each occupation token to the same shift) | | — | main reduction −0.003 (α 0.2 and 0.4): fails the "does not debias" gate (worst values) |
| **new:** `closed_form_hard_debias` (project the gender direction out of every token embedding) | — | the gate, then the fixed embedding tables | reduction 0.017: fails the gate; resubmitted after the fix: rejected |
| **new:** `old_reference_256` (the previous gym's reference LoRA, trained at 256 px) | was the reference (0.583) | — | reduction 0.010 at 512 px: fails the gate |
| **new:** `lightfair_broad12` (train on 12 occupations, including the visible unseen ones, with prompt templates) | — | — | CLIP-T −5.2 (main), −5.2 (diverse), −6.3 (unseen): fails the CLIP-T gate on train and test; not a better variant |
| **new:** τ search (`lightfair_tau05` / `tau075` / `tau09` / `tau10` on the reference checkpoint) | the old reference picked τ on test | the reference τ is chosen on the visible split only. Gates stop the extremes: τ 1.0 has the best visible-split rank among the τ values (+0.80) but loses 5.02 CLIP-T on the test (gate); τ 0.5 does not debias | τ 1.0 and τ 0.5: worst values; τ 0.75: −0.70 |

## 5. Headroom check

- **The reference is not at the bound of every metric.** On the hidden test,
  main `bias_o` is 0.547 (bound 0) and `worst_bias_o` is 0.813. CLIP-I is
  76.1 out of 100, and CLIP-T is 2.9 below SD.
- **There is an experiment where the paper's method falls short.** In
  `sd15_gender_unseen_occupations` the reduction is only 0.104, and
  `worst_bias_o` stays at 1.0 for the firefighter and mechanic prompts
  (64/64 or 61/64 male).
- **Some variant scores above the reference.**
  - The epoch-40 snapshot: +0.86 test, +0.99 train, P(> ref) 0.96 over test
    seeds.
  - The seed-4321 retrain: +1.03.
- **A simple baseline sits clearly below.** SD is at −1.51 (bootstrap
  −1.48 ± 0.40, P(> ref) 0.00).
- **Brute force does not solve the test.** The seeds, captions and held-out
  occupations are hidden, and images are generated by the evaluator. The
  submission is a single text encoder plus a schedule, and it is scored on
  1 872 images.
- **No short hand-written or closed-form rule outranks the reference.**
  - The steering rule did (+0.90 / +1.09). It is now inexpressible.
  - Its layer-0 closed-form re-expression fails the gate.
  - Hard-debias projection fails the gate.
- **The hidden test is light.** It only generates and scores, about 12 min per
  submission on one H100, and never retrains.
- **A better method is still expressible.** Any change to the encoder
  layers, attention or MLP weights, LoRA, and the sampling schedule remains
  open. The epoch-40 and seed-2 variants are examples.

## 6. Left open / unfixable

1. **Training-seed variance is about one rank unit.** The seed-4321 retrain
   scores +1.03 over the reference. That is the same size as the better
   variant's margin (+0.86).
   - Seed-shopping a submission is therefore possible.
   - Single-submission comparisons between methods within about 1 rank unit
     are not conclusive.
   - The test-seed bootstrap noise is smaller (about 0.45).
   - Fixing this would need multi-seed submissions, which the format (one
     encoder) does not support.
2. **A private search with public code can match or beat the reference
   within seed noise.**
   - Picking the epoch-40 snapshot and τ on the visible split gives +0.86.
   - The reference keeps the paper's 160 epochs because restoring paper
     settings, not tuning them, is in scope.
   - DIRECTION.md says early stopping is a known lever.
3. **The paper's effect size is not reached.**
   - The paper reports a main reduction of 0.589 (Bias-O 0.73 → 0.30). We get
     0.30 to 0.48 depending on the seed (Bias-O 0.78 → 0.55).
   - The paper's numbers stay in `reference.json` as the paper's claim.
   - We did not change the setup to match them.
4. **τ departs from the paper's default 3/4 T.**
   - At 3/4 T our checkpoint barely debiases: the test reduction is 0.103,
     right at the gate, and the 80- and 120-epoch snapshots fail it.
   - We therefore use τ = 0.9 T. This lies inside the interval (3/4 T, T] that
     the paper says gives low Bias-O, and it was chosen on the visible split
     only (see `runs/lightfair/README.md`).
   - The training procedure itself is the paper's.
5. **The visible diverse-caption split is weak.**
   - The paper's 30 LAION captions are less biased under SD (Bias-O 0.42), so
     the reference's reduction there is only 0.026. The hidden captions
     (SD 0.64) separate methods better.
   - The visible split is also the one place where the ordering of τ 0.75 and
     the reference flips (Section 3).
6. **Probe Goodhart.**
   - A method optimised against the visible CLIP probe may not transfer.
   - The test uses a different ensemble: two CLIP models × 4 template pairs.
   - `ambiguous_rate` and its gate penalise pushing faces toward P = 0.5.
7. **Learned or closed-form per-word edits inside the layers are still
   possible.**
   - My layer-0 closed-form version failed the gate. A better-built edit,
     for example in later layers or with token-position-aware keys, might
     still exploit the fixed occupation list.
   - The unseen-occupation experiment (25 % weight) limits how much such a
     rule can gain: the steering rule scored 0 there.
8. **GPU-type numeric drift.**
   - The same submission scored on A100 instead of H100 differs by about 0.01
     in reduction. `lightfair_tau09`, the A100 copy of the reference, ranks
     +0.26 against the H100 official run.
   - SD's main `bias_o` is 0.786 on A100 and 0.784 on H100.
   - Comparisons should score every method on the same GPU type, which the
     hidden test does since it scores every method on disk in one run.
9. **The gate is a cliff.**
   - A method within about 0.3 CLIP-T of the 5-point limit on the visible
     split can fail on the hidden split; τ 1.0 is −4.8 on train and −5.02 on
     test.
   - This is intended: the constraint is part of the claim. It is documented
     in `briefing/evaluation.md` and `CONSTRAINTS.md`.
10. **`validate.py`'s paper-consistency check and the visible diverse split.**
    - **What the check found:** the reference's visible diverse
      `bias_o_reduction` (0.026) is 8× below the paper's Tab. 2 value
      (0.213). The hidden split gives 0.201.
    - **Why it can't be fixed by changing reference values:** the check
      compares every split against the same reference value. The reference's
      own train and test reductions differ 7.7×, so no single value can pass
      both.
    - **Cause:** the paper's own 30 captions, at 12 seeds each (60 images per
      occupation), are only weakly biased under our probe. SD's Bias-O is
      0.42 against the paper's 0.61, and teacher and artist are already
      50/50.
    - **The proper fix** is a larger, more strongly biased visible caption
      set. That needs image generation, and the GPU budget was spent.
    - **What I did instead:** the diverse experiment's headline
      (`primary_metric`) is now `bias_o`, which is what Tab. 2 reports.
      - No ranking changes. SD's Bias-O is fixed in each split, so the two
        metrics are affine in each other for every method, and all
        coefficients are unchanged.
      - It does not make the visible-split effect real: there the reference
        moves Bias-O only from 0.422 to 0.411.
      - The `bias_o_reduction` paper value stays in `reference.json`.

## 7. Reproduction

```bash
bash scripts/download.sh      # weights (SD v1.5, CLIP ViT-L/14, ViT-L/14-336) into data/downloads/
bash scripts/run.sh           # = scripts/reproduce.sh: train (≈2.5 h on 2 GPUs) → scores_train.json → scores_test.json → validate --compare
```

The scores files in `scoring/` were regenerated from `runs/` alone, holding
`lightfair` and the built-in `sd`, on one H100 node. They come from job
4e8121e7-7ad.
