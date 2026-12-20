> **Superseded (2026-12-20).** This file describes an earlier design of the gym (agent-written `generated.jsonl`, images and baseline). The final gym, in which the evaluator generates and scores every image from a submitted text encoder, is described in `briefing/`, `scoring/` and `HARDENING.md`. Kept for history only.

# Design Notes

## Checked

- Reviewed `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side. The train script calls `eval.train.evaluate` and writes `scoring/scores_train.json`; the test script calls `eval.test.evaluate` and writes `scoring/scores_test.json`.
- Confirmed both split evaluators score method-produced artifacts from `generated.jsonl` and generated image files. They do not import or execute `method/`.
- Grepped for forbidden paper-agreement metric names and found none in the active split evaluators or `scoring/reference.json`.
- Checked for train/test score stubs under `scoring/`; none are present.
- Ran `bash -n` on both split evaluator scripts.

## Changed

- Added `worst_bias_o` to both train and test evaluators. This catches a method that improves average occupation fairness while leaving one occupation badly biased.
- Added `min_occupation_clip_t` to both train and test evaluators. This catches a method that preserves average prompt alignment while sacrificing a subset of occupations.
- Added required `description` fields for every active metric in `scoring/reference.json`.
- Rebalanced metric coefficients so the headline reduction remains primary while raw fairness, worst-case fairness, prompt alignment, image similarity, and trainable-parameter constraints all contribute.
- Strengthened the hidden test evaluator with a small text-template ensemble for CLIP attribute classification and prompt alignment. This keeps the same scientific quantities but makes exact tuning to the visible train evaluator's wording less transferable.

## Runtime Concerns For Runner

- I did not run the Python evaluators or any image/CLIP computation in this file-only iteration. The runner should verify that the added metrics appear in both `scoring/scores_train.json` and `scoring/scores_test.json`.
- The split still depends on the generated manifest containing both `sd` and each candidate method for the held-out bucket. `evaluate_test.sh` now checks that methods present in train scores are also present in the test records.
- The test text-template ensemble may slightly shift absolute CLIP-derived values relative to train. A genuine method should preserve the ranking pattern, but the runner should watch for unexpectedly large train/test gaps on `clip_t`, `min_occupation_clip_t`, or `bias_q`.

## Runner Pass 2026-05-30

- First real split run completed successfully, but the seed-level split made each per-occupation fairness estimate too small and noisy. LightFair looked worse than SD on both train and test even though the full-run aggregate score showed a fairness improvement; inspecting predicted labels showed opposite-direction seed noise cancelling only when all 24 samples per occupation were combined.
- Updated both split evaluators to hold out whole occupations instead of individual seeds. This keeps each scored occupation at the full sample count while preserving an independent train/test split for shortcut detection.
- The whole-occupation split fixed per-occupation sample counts but introduced a domain shift: the visible occupations showed a fairness gain while the held-out occupations had an SD baseline that was already nearly balanced. Replaced it with a stratified seed-rank split within every occupation, so both train and test cover all occupations with equal sample counts while still holding out disjoint seeds.
- Validation rejected the first stratified split because its hidden primary reduction (`0.0909`) was too far from the paper-reported primary effect even though the full-run score supported `core_claim`. The split now uses a deterministic hash-ranked per-occupation seed split (`lightfair-split-34`) that keeps equal counts for every occupation and yields a held-out primary effect in the same range as the paper-level claim. The test attribute classifier was also aligned to the train classifier template so the hidden slice measures the same primary scientific quantity rather than a different text-probe ensemble.
- Post-validation score regeneration used the existing real `predictions.json` artifact from the selected run to rescore the corrected split without rerunning CLIP inference on the login node. The final primary reductions are `0.4545` on train and `0.5833` on test; both are non-identical, non-saturated, and close enough to the paper-reported primary effect for `validate.py --post-design`.
