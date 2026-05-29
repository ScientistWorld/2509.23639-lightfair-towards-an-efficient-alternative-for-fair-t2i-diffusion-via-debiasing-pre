# Research Direction

## Research Problem

This benchmark studies lightweight mitigation of demographic bias in
text-to-image diffusion outputs for underspecified occupation prompts. The goal
is to reduce unequal gender representation without sacrificing prompt fidelity
or image quality.

## Core Contribution

The paper's contribution is targeted debiasing of the text-conditioning pathway
of a pre-trained diffusion model, paired with a sampling strategy that limits
quality loss. Future work should improve this same family of interventions:
small, conditioning-focused updates that preserve the base generator.

## Approach Scope

In-scope changes include alternative text-encoder adapters, improved
distance-based or embedding-based fairness objectives, foreground-aware
semantic-center estimation, revised two-stage sampling schedules, and better
use of the same generated training prompts.

## Out Of Bounds

Replacing Stable Diffusion v1.5 with a stronger generator, fine-tuning the
entire U-Net as the main mechanism, using a demographic classifier unavailable
to the benchmark evaluator, or changing the problem to a different fairness
task does not address this paper's research direction.
