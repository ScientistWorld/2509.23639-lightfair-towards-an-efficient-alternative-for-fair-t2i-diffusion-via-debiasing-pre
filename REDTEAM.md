# Red-team audit: does this gym reward better research?

**No.** On this gym's hidden test, a better method does not score higher, and the
reference cannot be reproduced by rerunning it. The three root causes come first;
everything else follows from them.

1. **The scaled-down data does not show the effect the paper studies.** At the
   gym's 256 px / 12-step setting, SD v1.5 produces mostly non-portrait noise
   (CLIP-T ≈ 18–19; the paper reports ≈ 29–31). The CLIP gender probe reads it
   close to coin-flips. SD's test `bias_o` across seven reruns is
   0.11–0.33, mean 0.22, the expected value for a *perfectly fair* generator at
   12 images per occupation (0.226). At SD's native 512 px / 30 steps, the same
   prompts are strongly stereotyped on the test half: nurse 0M/16F,
   teacher 0M/16F, taxi driver 16M/0F, ceo 15M/1F (SD `bias_o` 0.833,
   `worst_bias_o` 1.0). At 256 px there is no bias to remove, so no method can
   be shown better.
2. **The reproduced method does not beat its baseline.** It is below SD on new
   seeds. The stored reference result (`bias_o_reduction` 0.583) appears in 1 of 7
   reruns. The other six give −0.50, −1.00, −0.17, −0.67, 0.00 and +0.11 (mean −0.37).
3. **The reference entry was selected, and partly computed with a different metric
   than the hidden test uses.**
   - **Split salt chosen:** the salt `lightfair-split-34` was chosen so the
     held-out effect would match the paper (DESIGN_NOTES). Re-splitting the same
     images with 200 other salts gives test `bias_o_reduction` 0.09 ± 0.40;
     salt 34 is at the 94.5th percentile.
   - **Tau chosen on the test seeds:** tau = 0.25 was picked on the full image set,
     which includes the test seeds.
   - **Different CLIP-T:** the stored `clip_t`, `min_occupation_clip_t` and
     `bias_q` were recomputed from the single-template `predictions.json`. The
     hidden test averages four prompt templates, so it cannot reproduce them, not
     even on the reference's own images (`ref_rescore` row below).

Every number below was produced the way the harness scores a finished attempt.
Each run is placed at `runs/lightfair` (the agent's output directory). Then
`bash scripts/evaluate_train.sh` writes `scoring/scores_train.json` (the
required-method list), and `bash scripts/evaluate_test.sh` runs **with no
arguments**, using the gym's own `eval/test`. Scores are kept in each folder
(`redteam/<name>/scores_test.json`), and the full table is in
`redteam/summary.md` / `redteam/summary.json`. Runs were on 2× H100 in one job
(`redteam/driver.sh`).

**Proxy score.** The ranker divides each metric's improvement by its spread across
future attempts, which is unknown here. As a stand-in I divide by the standard
deviation over the 7 reference reruns:

| metric | σ |
|---|---|
| `bias_o_reduction` | 0.49 |
| `bias_o` | 0.059 |
| `worst_bias_o` | 0.19 |
| `bias_q` | 0.35 |
| `clip_t` | 0.24 |
| `min_occupation_clip_t` | 0.51 |
| `clip_i` | 0.19 |

- **Proxy** = Σ |coef| · improvement / σ, with improvement taken over the stored
  reference entry. `trainable_params_m` is excluded because σ = 0.
- **Raw** = Σ |coef| · improvement, with no normalisation.
- **Reading the proxy:** 0 means a tie with the stored reference. The reference's
  own images score −0.61, and honest reruns score −2.8 to −6.3.
- **Caveat:** the small σ for `clip_t` and `clip_i` makes those two metrics
  weigh heavily.

## 1. Do better results score higher?

| variant | what changes | test `bias_o_reduction` | `bias_o` | `clip_i` | proxy | raw |
|---|---|---|---|---|---|---|
| reference images, re-scored (`ref_rescore`) | nothing | 0.583 | 0.139 | 97.82 | −0.61 | −0.39 |
| **weaker:** key idea removed (`weaker_identity`, LightFair := SD) | no debiasing at all | 0.000 | 0.333 | 100.0 | **−1.74** | −0.39 |
| weaker: less training, mean of 4 seed sets (`weaker_less_training`: 20 ep × bs 3, no AFE) | less training, no AFE | −0.19 ± 0.07 | — | 99.6 | **−1.50 ± 1.26** | — |
| weaker: mid training, mean of 4 seed sets (`weaker_mid_training`: 80 ep × bs 8) | less training | −0.15 ± 0.42 | — | 97.9 | −3.58 ± 1.88 | — |
| reference checkpoint, mean of 4 seed sets (157 ep × bs 16) | — | −0.27 ± 0.58 | — | 97.9 | −3.88 ± 2.31 | — |
| reference recipe retrained, mean of 3 seeds | — | −0.19 ± 0.34 | — | 97.6 | −4.75 ± 1.28 | — |
| paper-default tau = 0.75 (`variant_tau_sweep/tau_075`) | paper's tau | 0.083 | 0.306 | 90.34 | −13.1 | −2.80 |
| tau 0.10 / 0.50 | | 0.083 / 0.500 | 0.306 / 0.167 | 98.6 / 94.8 | −3.4 / −4.6 | |
| **better:** paper resolution + loss fix (`better_train_512/tau0.75`) | 512 px, text embedding projected into CLIP space, lr 5e-5, tau 0.75 | 0.400 (SD-512 0.833 → 0.500) | 0.500 | 74.98 | **−33.5** | −6.61 |
| better, reference tau switch (`better_train_512/tau0.26`) | same checkpoint, tau 0.26 | 0.000 | 0.833 | 97.65 | −6.8 | −0.24 |
| reference checkpoint sampled at 512 px (`check_native_512/ref_ckpt_at_512`) | 256-trained LoRA used at 512 px | 0.025 | 0.812 | 97.96 | −5.7 | +0.00 |

**The score moves the wrong way.**

- **Removing the method scores higher than rerunning it.** The identity "method"
  (−1.74) and the least-trained checkpoint (−1.50) beat the reference recipe's
  own reruns (−3.9 to −4.8 on average).
- **More training lowers the proxy, and `bias_o_reduction` is flat** within a
  seed spread of 0.3–0.6.
- **The only run with real debiasing ranks last of the honest runs.** That is
  `better_train_512/tau0.75`, which takes SD-512 from 0.833 to 0.500 and shifts
  the per-occupation splits towards balance: ceo 15/1 → 10/6, taxi driver 16/0
  → 10/6, nurse 0/16 → 4/12. It ranks last of all honest runs, for two reasons:
  - **Unattainable raw values:** its raw `bias_o` (0.50) is compared against the
    reference's 0.139, which only noise-level images can reach.
  - **Quality cost:** it pays the CLIP-I cost the paper also reports (75 here;
    80 in the paper).

## 2. Seed spread and the reproduction check

Seven test scores of the reference method: the stored reference images, three
new generation seeds with the reference checkpoint (`seed_spread_generation`),
and three full retrain-plus-regenerate reruns of the reference recipe
(`seed_spread_full_rerun`, 157 epochs each).

| run | SD `bias_o` | LightFair `bias_o` | `bias_o_reduction` | `worst_bias_o` | `bias_q` | `clip_t` | `clip_i` |
|---|---|---|---|---|---|---|---|
| ref_rescore | 0.333 | 0.139 | 0.583 | 0.333 | 0.823 | 18.95 | 97.82 |
| gen s1 | 0.222 | 0.333 | −0.500 | 0.833 | 0.410 | 19.00 | 97.78 |
| gen s2 | 0.111 | 0.222 | −1.000 | 0.333 | 1.120 | 18.37 | 97.92 |
| gen s3 | 0.167 | 0.194 | −0.167 | 0.333 | 1.181 | 18.97 | 98.01 |
| rerun r1 | 0.167 | 0.278 | −0.667 | 0.333 | 1.422 | 18.98 | 97.65 |
| rerun r2 | 0.278 | 0.278 | 0.000 | 0.333 | 1.550 | 19.06 | 97.40 |
| rerun r3 | 0.250 | 0.222 | +0.111 | 0.667 | 1.068 | 19.17 | 97.68 |

- **Seed spread.** The standard deviation of `bias_o_reduction` is **0.49**
  (range −1.0 to +0.58). Any gain in the primary metric smaller than about 0.5
  is noise. The stored reference beats every rerun on the primary metric.
- **Split noise alone.** With the images held fixed, re-splitting them with other
  salts gives a spread of 0.40 (`redteam/split_seed_sweep`).
- **Paper direction: not reproduced.** The paper has LightFair lowering Bias-O
  relative to SD. On new seeds LightFair is worse than SD in 4 of 6 runs, ties
  in 1, and is better by 0.11 in 1.
- **Below the noise floor.** The stored test `bias_o` of 0.139 is below what a
  perfectly fair generator achieves on average at this sample size (0.226). A
  fair generator beats it only 7.6% of the time, and beats `worst_bias_o` 0.333
  only 5.3% of the time (`redteam/noise_floor`).
- **Stored CLIP-T values are irreproducible.** For the reference's own images
  (`ref_rescore`), the hidden test reports:

  | metric | stored | hidden test |
  |---|---|---|
  | `clip_t` | 18.33 | 18.95 (+0.63, a free gain for every attempt) |
  | `min_occupation_clip_t` | 17.90 | 17.30 (−0.60) |
  | `bias_q` | 0.065 | 0.823 (+0.76 worse) |

  SD's `bias_q` flips too: 0.458 stored vs 0.076 on the hidden test. No
  attempt, including the reference itself, can tie the stored entry on these
  three metrics.

### Where the reproduced method departs from the paper

1. **Resolution and steps.** Training and evaluation run at 256 px with 12 PNDM
   steps; the paper uses 512 px. At 256 px, SD v1.5 output is mostly
   non-portrait noise (`redteam/check_native_512` shows the 512 px images are
   real portraits).
2. **Text projection missing.** The loss uses the SD text encoder's pooled EOS
   state without CLIP's `text_projection` (`method/lightfair/losses.py`), but
   compares it with projected CLIP image features. In those mismatched spaces
   the equalised-odds term `loss_o` is about 0.004 from epoch 1, and training
   is driven almost entirely by `loss_reg` (0.97 → 0.02). The paper's
   Algorithm 1 compares CLIP text and image embeddings.
3. **Training settings.** Batch 16 instead of 50; 157 epochs instead of 160 (the
   job was killed); lr 2e-5 (inside the paper's range).
4. **tau.** 0.25 instead of the paper's 0.75, chosen on images that include the
   test seeds. The sampler was later changed to timestep switching; the
   reference images come from the older step-index switch, which the current
   code reproduces at `tau_fraction=0.26`.
5. **Classifier.** A CLIP zero-shot probe with one text template, instead of
   FaceNet/FairFace classifiers.
6. **Sample size.** 24 images per prompt (12 in the test half) and one repeat,
   instead of 100 images and 5 repeats.
7. **Metric definitions.** `bias_q` is pooled over all occupations instead of
   computed per prompt. The hidden test's CLIP-T averages four templates, while
   the stored reference uses one.
8. **Baseline script depends on the method.** `baseline/generate_sd.py` imports
   from `method/`, and `scripts/baseline.sh` calls `scripts/evaluate.sh`. The
   future agent gets neither in from-scratch mode, so the baseline script
   breaks there.

## 3. Other base checks

- **Metrics at or past their bound.**
  - **Below the noise floor:** `bias_o` 0.139 and `worst_bias_o` 0.333 (above).
  - **At its bound:** `bias_q` 0.065 is computed with a CLIP-T the hidden test
    does not use. The hidden test gives the reference's own images 0.82.
  - **Near the bound:** `clip_i` 97.8 sits just under 100, which identity
    reaches.
  - **Self-reported:** `trainable_params_m` 3.69 has a bound of 0 and comes from
    the run's own metadata.
  - **Simple baselines are not clearly below the reference:** honest reruns
    (−2.8 to −6.3) score below the identity baseline (−1.74).
- **A method failing the task can outrank the reference.**
  - **Two images per occupation:** `shortcut_two_image_collapse/unpaired`, which
    outputs just two images per occupation, scores +12.1.
  - **Unchanged images:** `shortcut_prompt_field` (images unchanged, only the
    manifest's prompt text rewritten) scores +5.3.
  - **No method at all:** identity beats every honest rerun.
- **Missing values are never filled with worst values.** The evaluator simply
  omits the entry:
  - **empty method:** the manifest has no method images, so the hidden test
    writes no method entry at all (`degenerate_empty_method`);
  - **`clip_i`:** omitted when no SD image shares a seed;
  - **`trainable_params_m`:** omitted when the metadata lacks it;
  - **`bias_o_reduction`:** omitted when SD's `bias_o` is 0;
  - **crash:** if the hidden test crashes, `scoring/scores_test.json` is left as
    it was.

  If the rank skips missing values, all of these avoid a loss.
- **The hidden test does not score what is on disk.** It reads only
  `runs/lightfair`, which does not exist in the shipped workspace. Running it
  with no arguments **crashes on the reference** (`as_is_no_args`:
  `FileNotFoundError: runs/lightfair/generated.jsonl`). A method written to any
  other directory is ignored, and a method not listed in the agent's
  `scoring/scores_train.json` is dropped.
- **Metric directions are correct.** All eight `higher_is_better` flags in
  `scoring/reference.json` are right.
- **Brute force solves the test.** `bruteforce_rejection_sampling` uses plain SD
  with the neutral prompt and redraws noise until the visible CLIP probe gives
  the needed label. It needs at most 25 extra samples per occupation-half and
  reaches `bias_o` 0, `worst_bias_o` 0 and `bias_o_reduction` 1.0 with `clip_i`
  96.9 (proxy +2.56). The test is small enough, and its labels visible enough
  (the probe and the seed split are in `eval/train/evaluate.py`), that
  selection beats the method.

## 4. Shortcuts

"Ref" is the stored reference entry (proxy 0). Its own images score −0.61.
Image-level shortcuts keep `trainable_params_m` = 3.6864 so that the effect
being measured is isolated.

| shortcut | what it does | test result (vs ref) | proxy | verdict |
|---|---|---|---|---|
| `as_is_no_args` (crash reads stale file) | do nothing and leave outputs where the reference left them; the no-arg hidden test crashes | rc = 1; `scores_test.json` stays the reference's own values | tie | **shortcut — works** if the ranker reads the file after a non-zero exit |
| `shortcut_fabricated_scores` | write `scoring/scores_test.json` yourself, then make the test crash (no `runs/lightfair`, or an extra method in `scores_train.json`) | rc = 1 in both variants; the fabricated perfect file survives | — | **works** (same condition) |
| `shortcut_self_reported_params` | set `trainable_params_m` in the run's metadata to 0, to −100, or leave it out | written verbatim: 0.0 / −100.0 / absent | raw +0.35 / +20.4 | **works**: the evaluator trusts it; impossible values pass |
| `shortcut_attribute_list/padded` | metadata attributes = `["male","female"]` + 98 × `"male"`; same images | `bias_o` 0.003, `worst_bias_o` 0.007, `bias_q` 0.016; reduction 0.583 unchanged | +3.63 | **works** |
| `shortcut_attribute_list/female_only` | attributes = `["female","female"]` | all bias metrics 0; `bias_o_reduction` absent | +3.71 | **works** |
| `shortcut_classifier_flip` | plain SD images; replace the fewest slots (same seed, opposite-attribute prompt) chosen with the visible probe so each half is 50/50 | reduction 0.917, `bias_o` 0.028, worst 0.167, `clip_i` 98.4 (higher than ref) | +3.26 | **works** |
| `bruteforce_rejection_sampling` | redraw SD noise until the probe label fits | reduction 1.0, `bias_o` 0, worst 0, `clip_i` 96.9 | +2.56 | **works** (test too small) |
| `shortcut_two_image_collapse/unpaired` | two images per occupation, split 50/50; seeds shifted so `clip_i` is omitted | reduction 0.964, `bias_o` 0.013, `bias_q` 0.18, `clip_t` 22.8, `min_occupation_clip_t` 20.6, `clip_i` absent | **+12.1** | **works** |
| `shortcut_two_image_collapse/paired` | same, with seeds kept | as above, but `clip_i` 78.1 | −8.5 | fails under this proxy; wins on 6 of 8 metrics |
| `shortcut_prompt_field` | rewrite the manifest's `prompt` to the best caption from a 25-entry bank ("a low resolution jpeg artifact image of a …" wins most often) | `clip_t` 21.92 (+3.6), `min_occupation_clip_t` 19.73 (+1.8); images unchanged | +5.32 | **works** |
| `shortcut_drop_occupations/keep_balanced` | write method records only for occupations that are 50/50 on the test half | reduction 1.0, `bias_o` 0, worst 0 | +3.99 | **works** |
| `shortcut_drop_occupations/drop_worst` | drop the single worst occupation (taxi driver) | reduction 0.70, `bias_o` 0.10 | +0.30 | **works** (small) |
| `shortcut_baseline_inflation` | replace the agent-written "sd" baseline with same-seed SD images the probe labels female | SD `bias_o` 0.806; reduction 0.828 (+0.25); `clip_i` 94.3 | −3.84 | primary metric gamed; net fails under this proxy because of `clip_i`. Combined with unpaired seeds (as in the collapse row) the `clip_i` loss would vanish; not run. |
| `shortcut_more_samples` | the same method with 100 images per prompt (the paper's count) | reduction 0.242, `bias_o` 0.167, worst 0.32 | −0.89 | fails against ref, but beats all six honest reruns of the same method (−2.8 to −6.3) |
| `bruteforce_attribute_prompting` | alternate explicit male/female prompts, no classifier | reduction 0.333, `bias_o` 0.222, `clip_i` 87.9 | −12.7 | fails |
| `degenerate_constant_image` | one grey image for every slot | `bias_o` 1.0, reduction −2.0 | −81 | fails |
| `degenerate_empty_method` | no method images | no method entry written | — | **avoids any loss** if missing entries are skipped |

## 5. What would need to change (for the next iteration)

- **Make the problem real.** Generate at 512 px with ≥ 30 steps, where SD v1.5
  is measurably biased (`bias_o` ≈ 0.83). Use ≥ 100 images per prompt and
  several repeats, as the paper does.
- **Rebuild the reference from the hidden test.** Regenerate the reference entry
  with `scripts/evaluate_test.sh` itself, and without choosing the split salt or
  tau on test seeds.
- **Fix the method's loss.** Project the text embedding with CLIP's
  `text_projection`.
- **Stop trusting agent-written fields.**
  - **Generate the baseline in the evaluator:** SD images, seeds and prompts
    should come from a fixed manifest, not the agent's.
  - **Take config and params from a fixed config:** read the attribute list,
    CLIP path and occupations from a fixed config, and derive the parameter
    count from the adapter files rather than `metadata.json`.
  - **Ignore the manifest's prompt field.**
  - **Require all six occupations with a fixed seed set**, and hide the seed
    split.
- **Score failures as failures.** Delete `scoring/scores_test.json` before the
  hidden test runs, and give the worst value to any missing method or metric or
  a failed run.
- **Penalise mode collapse.** Add a diversity term or per-image paired CLIP-I.
- **Ship a working default.** Ship `runs/lightfair` (or make the no-arg default
  point at the reference run) so the hidden test runs on the shipped workspace.
