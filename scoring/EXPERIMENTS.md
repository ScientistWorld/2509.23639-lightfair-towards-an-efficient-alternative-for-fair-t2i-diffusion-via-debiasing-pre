# Experiment Overview

## sd15_gender_occupations

Tests whether a debiased Stable Diffusion v1.5 system reduces gender imbalance
for neutral occupation prompts while maintaining prompt-image alignment and
image similarity to the baseline generations. The experiment uses the six
occupation prompts emphasized in the paper's main gender-bias benchmark and
compares the reproduced system against the unchanged SD v1.5 baseline.

Current reproduced result: the selected reduced-scale run improves the primary
occupation-level gender imbalance reduction metric (`bias_o_reduction`) and
the raw imbalance metric (`bias_o`) while preserving the lightweight adapter
and image-similarity constraints. The secondary quality-parity metric
(`bias_q`) is not improved relative to this run's SD baseline and remains the
main target for future work.
