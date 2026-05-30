# Research Direction

## Research Problem

This benchmark studies lightweight mitigation of demographic bias in
text-to-image diffusion outputs for underspecified occupation prompts. The goal
is to reduce unequal gender representation without sacrificing prompt fidelity
or image quality.

## Core Contribution

The paper's contribution is targeted debiasing through lightweight changes to
the conditioning side of a pre-trained diffusion model while preserving the
base generator. Future work should improve this same family of interventions:
small, conditioning-focused updates that preserve generation quality.

## Approach Scope

In-scope changes include alternative lightweight conditioning modules, improved
fairness objectives over the same prompt family, better use of the generated
training prompts, and sampling-time choices that preserve prompt fidelity.

## Out Of Bounds

Replacing Stable Diffusion v1.5 with a stronger generator, fine-tuning the
entire U-Net as the main mechanism, using a demographic classifier unavailable
to the benchmark evaluator, or changing the problem to a different fairness
task does not address this paper's research direction.
