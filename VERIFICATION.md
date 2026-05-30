# Verification Report

## Initial Assessment

The workspace contained a real LightFair implementation and validated
`core_claim` scoring artifacts, but the final state was inconsistent: the prior
turn had left `MILESTONES.md` and `action.yaml` at `method_runs` while
`scoring/scores.json` still contained the selected reduced-scale run that
supports the core claim. The strict problem-definition files were mostly
method-agnostic, and `python validate.py --compare` already passed before the
final cleanup.

## Issues Found

- Minor: `scoring/EXPERIMENTS.md` described the reproduced result as preserving
  a "lightweight adapter", which leaked method terminology in a strictly
  method-agnostic file.
- Minor: `scripts/download.sh` used the older `runwayml/stable-diffusion-v1-5`
  Hugging Face repository, whose page returned 401 in the final verification
  check. The maintained `stable-diffusion-v1-5/stable-diffusion-v1-5` path
  returned 200 and exposes the same required files.
- Minor: top-level `scoring/scores.json` lacked two non-primary constraint
  metrics already defined in `reference.json` and implemented in the evaluator:
  `worst_bias_o` and `min_occupation_clip_t`.
- Minor: `eval/evaluate_lightfair.py` only attached `trainable_params_m` to a
  method literally named `lightfair`, instead of any non-baseline method that
  reports trainable parameters.
- Cosmetic: generated Python `__pycache__` directories were present.

## Fixes Applied

- Reworded `scoring/EXPERIMENTS.md` and `scoring/DIRECTION.md` to keep public
  gym guidance high-level and method-safe.
- Switched `scripts/download.sh` to the verified
  `stable-diffusion-v1-5/stable-diffusion-v1-5` Hugging Face repository.
- Added `worst_bias_o` and `min_occupation_clip_t` to `scoring/scores.json`
  from the saved prediction artifacts, and documented them in
  `scoring/TARGETS.md`.
- Generalized `eval/evaluate_lightfair.py` so any non-SD method can report the
  trainable-parameter constraint through run metadata.
- Removed generated `__pycache__` directories.
- Restored `MILESTONES.md`, `CHECKLIST.md`, `PROGRESS.md`, and `action.yaml`
  to a consistent final `core_claim` state.

## Final Judgment

The workspace is ready to serve as a research gym. Improve-mode agents can run
the existing method and compare against the reproduced scores. From-scratch
agents can use the method-agnostic problem, data configuration, and evaluator
without importing or seeing the paper method. The main scientific limitation is
that the accepted score is a reduced-scale, tau-selected run: it reproduces the
primary occupation-level debiasing claim and constraints, but not the secondary
quality-parity metric or a broader paper-scale benchmark.

- Milestone: core_claim
- Ready for gym use: yes
- Confidence: medium
- Key limitation: reduced-scale tau-selected reproduction; secondary quality
  parity is not reproduced.
