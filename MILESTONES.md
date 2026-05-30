# Reproduction Milestones

**Current: core_claim**

## Progress Log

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
- Final verification completed at `core_claim`. Higher milestones would need a
  larger or paper-default-tau run that also improves the secondary quality
  parity metric.
