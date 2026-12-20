# Overview

LightFair (paper in `paper/`) debiases Stable Diffusion by changing only its
CLIP text encoder. A LoRA update is trained so that a neutral prompt's
embedding sits at equal distance from the image centroids of each attribute.
The images come from the model itself, and a two-stage sampler limits the
quality cost.

This gym scores any text-encoder change for SD v1.5 on gender balance in
three settings: the paper's six benchmark occupations, caption-style prompts
about them, and occupations outside the benchmark. Fidelity metrics and gates
sit alongside each balance metric. The reference submission
`runs/lightfair/` is the paper's method at its training settings. It
reduces the imbalance on the benchmark occupations by about 30% on the
hidden split, at a visible fidelity cost, and much less on unseen
occupations.

Start with `briefing/problem.md` and `briefing/evaluation.md`. Run
`bash scripts/evaluate_train.sh` to score everything in `runs/` on the
visible split.
