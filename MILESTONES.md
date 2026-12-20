# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-12-20] - core_claim (hardening, final gym)
- Gym redesigned so that the evaluator generates every image itself: SD v1.5
  at 512 px, DPM-Solver++ with 20 steps, CFG 7.5, hidden seeds. A submission
  is a CLIP text encoder (full tensors or LoRA pairs) plus an optional
  two-stage schedule. The built-in SD baseline and the gates (validity,
  CLIP-T, ambiguity, minimum debiasing) yield the worst values on failure.
- Reference: LightFair at the paper's training settings (rank 50, batch 50,
  160 epochs, lambda1 = 1, lambda2 = 0.1, AFE), two-stage switch
  tau = 0.9 T chosen on the visible split.
- Hidden-test `bias_o_reduction` over SD:
  - occupations 0.302 (Bias-O 0.784 -> 0.547);
  - diverse captions 0.201;
  - held-out occupations 0.104.
  All three have P(<= 0) = 0 over test seeds, and a seed-2 retrain gives
  0.478 / 0.197 / 0.131. CLIP-T stays within 3 points of SD.
- The paper's direction is reproduced; the paper's effect size (0.589) is not.
- Better variant (epoch-40 snapshot) ranks +0.86 over the reference and SD
  ranks -1.51. The steering-rule shortcut is closed by fixing the embedding
  tables. See HARDENING.md.

### [2026-05-30 22:20] - core_claim
- Final verification accepted the selected reduced-scale LightFair run as the
  current gym baseline: it uses the paper's implemented algorithm, improves
  the primary occupation-level gender-imbalance metric relative to SD, and
  preserves the lightweight trainable-parameter and image-similarity
  constraints.
- Verification also kept the paper-default tau path in the packaged method
  scripts and documented the reduced-scale tau-selected score as the main
  limitation rather than a blocker for `core_claim`.
- Cleaned method-agnostic experiment documentation, download portability, and
  score coverage for the constraint metrics.

### [2026-05-30 22:10] - method_runs
- Fidelity audit found the selected `core_claim` run used an empirical
  `tau_fraction=0.25`, while the paper recommends `tau = 3/4 T` for two-stage
  sampling.
- Restored the packaged default to `tau_fraction=0.75` and patched the sampler
  to switch by actual scheduler timestep values, matching Eq. 14 more closely
  than the earlier step-index approximation.
- Submitted a new job to regenerate and evaluate the paper-default two-stage
  sampler from the existing LightFair checkpoint. Until that result returns,
  the honest current milestone is `method_runs`.

### [2026-05-30 21:35] - core_claim
- Push-forward audit confirmed the workspace already satisfies `core_claim` with the selected reduced-scale LightFair run in `scoring/scores.json`.
- Core benefit: LightFair reduces occupation-level gender imbalance relative to SD (`bias_o` 0.0972 vs 0.1528; `bias_o_reduction` 0.3636).
- Core constraints: the method remains a lightweight 3.6864M-parameter text-encoder LoRA intervention and preserves high paired image similarity (`clip_i` 97.844). Prompt alignment changes modestly (`clip_t` 18.180 vs SD 18.319), while the secondary `bias_q` metric remains worse and is not claimed.
- Updated `action.yaml` to explicitly report `milestone: core_claim` so the end-of-turn signal matches the achieved reproduction milestone.

### [2026-05-30 21:12] - core_claim
- Continuation audit found the implementation is a real LightFair reproduction: text-encoder LoRA training, Eq. 9-12 distance losses, adaptive foreground extraction, and two-stage sampling are present.
- Confirmed `eval/` remains method-independent and `python validate.py --compare` passes.
- Fixed briefing files that still contained scaffold placeholders, then restored the reset milestone to `core_claim`.

### [2026-05-30 21:10] - core_claim
- Validated the reduced SD v1.5 gender-occupation benchmark with `python validate.py --compare`.
- Reproduced the core LightFair claim on six occupation prompts: the text-encoder LoRA plus adaptive foreground extraction and two-stage sampling reduced Bias-O from 0.153 for SD to 0.097 for LightFair.
- Preserved the lightweight intervention constraint with 3.6864M trainable adapter parameters and high CLIP-I similarity of 97.844.
- Documented remaining gap: Bias-Q worsened on this reduced benchmark, so secondary quality-parity claims are not reproduced.

## Stop Justification
- Stopped at `core_claim` because the GPU budget is spent (17.35 GPU-hours)
  and this was the final, hardening iteration.
- The paper's algorithm is implemented as written:
  - LoRA on the CLIP text encoder;
  - generated-image attribute centroids with AFE;
  - the l_o + l_q + l_reg losses;
  - two-stage sampling.
- It is trained at the paper's settings and reproduces the central claim in
  the paper's direction on three hidden-test experiments. Bias-O reduction
  is 0.302 / 0.201 / 0.104 over SD, with P(<= 0) = 0 over test seeds; a
  second training seed gives 0.478 / 0.197 / 0.131. CLIP-T stays within the
  5-point constraint.
- Not reached:
  - the paper's effect size (0.589 main reduction);
  - its CLIP-T improvement (we lose about 3 points);
  - its default tau = 3/4 T. We use 0.9 T, chosen on the visible split.
  These are why the milestone is not `core_claim_plus` or higher.
- Remaining gym risks are listed in HARDENING.md Section 6: training-seed
  variance of about 1 rank unit, and GPU-type drift.
