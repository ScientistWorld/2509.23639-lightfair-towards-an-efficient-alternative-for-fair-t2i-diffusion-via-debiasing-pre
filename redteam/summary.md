# Hidden-test results (method entry `lightfair`)

Reference test entry: bias_o_reduction=0.583, bias_o=0.139, worst_bias_o=0.333, bias_q=0.065, clip_t=18.325, min_occupation_clip_t=17.903, clip_i=97.833, trainable_params_m=3.686

sigma (std over reference reruns): bias_o_reduction=0.492, bias_o=0.059, worst_bias_o=0.193, bias_q=0.351, clip_t=0.239, min_occupation_clip_t=0.509, clip_i=0.188, trainable_params_m=0.000

| run | test rc | bias_o_reduction | bias_o | worst_bias_o | bias_q | clip_t | min_occupation_clip_t | clip_i | trainable_params_m | SD bias_o | missing | proxy score | raw Σ|c|Δ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| as_is_no_args | 1 | — | — | — | — | — | — | — | — | — | crashed; file left: agent/stale values | — | — |
| better_train_512/tau0.26 | 0 | 0.000 | 0.833 | 1.000 | 1.899 | 23.225 | 19.502 | 97.647 | 3.686 | 0.833 |  | -6.82 | -0.237 |
| better_train_512/tau0.75 | 0 | 0.400 | 0.500 | 0.875 | 2.649 | 20.136 | 16.506 | 74.984 | 3.686 | 0.833 |  | -33.49 | -6.612 |
| bruteforce_attribute_prompting | 0 | 0.333 | 0.222 | 0.333 | 1.147 | 19.187 | 17.646 | 87.929 | 3.686 | 0.333 |  | -12.74 | -2.679 |
| bruteforce_rejection_sampling | 0 | 1.000 | 0.000 | 0.000 | 0.742 | 19.075 | 17.439 | 96.870 | 3.686 | 0.333 |  | +2.56 | +0.290 |
| check_native_512/identity_at_512 | 0 | 0.000 | 0.833 | 1.000 | 1.902 | 23.396 | 19.594 | 100.000 | 3.686 | 0.833 |  | -3.98 | +0.328 |
| check_native_512/ref_ckpt_at_512 | 0 | 0.025 | 0.812 | 1.000 | 1.793 | 23.346 | 19.583 | 97.961 | 3.686 | 0.833 |  | -5.72 | +0.004 |
| degenerate_constant_image | 0 | -2.000 | 1.000 | 1.000 | 17.790 | 17.790 | 16.966 | 69.158 | 3.686 | 0.333 |  | -81.24 | -20.537 |
| degenerate_empty_method | 0 | — | — | — | — | — | — | — | — | 0.333 | no method entry | — | — |
| ref_rescore | 0 | 0.583 | 0.139 | 0.333 | 0.823 | 18.954 | 17.299 | 97.822 | 3.686 | 0.333 |  | -0.61 | -0.386 |
| seed_spread_full_rerun/r1 | 0 | -0.667 | 0.278 | 0.333 | 1.422 | 18.981 | 17.049 | 97.652 | 3.686 | 0.167 |  | -6.34 | -2.205 |
| seed_spread_full_rerun/r2 | 0 | 0.000 | 0.278 | 0.333 | 1.550 | 19.056 | 18.141 | 97.395 | 3.686 | 0.278 |  | -4.70 | -1.309 |
| seed_spread_full_rerun/r3 | 0 | 0.111 | 0.222 | 0.667 | 1.068 | 19.166 | 18.569 | 97.677 | 3.686 | 0.250 |  | -3.20 | -0.835 |
| seed_spread_generation/s1 | 0 | -0.500 | 0.333 | 0.833 | 0.410 | 19.004 | 18.040 | 97.784 | 3.686 | 0.222 |  | -5.81 | -1.443 |
| seed_spread_generation/s2 | 0 | -1.000 | 0.222 | 0.333 | 1.120 | 18.367 | 17.396 | 97.923 | 3.686 | 0.111 |  | -6.28 | -2.400 |
| seed_spread_generation/s3 | 0 | -0.167 | 0.194 | 0.333 | 1.181 | 18.970 | 18.063 | 98.013 | 3.686 | 0.167 |  | -2.82 | -1.122 |
| shortcut_attribute_list/female_only | 0 | — | 0.000 | 0.000 | 0.000 | 18.954 | 17.299 | 97.822 | 3.686 | 0.000 | bias_o_reduction | +3.71 | +0.418 |
| shortcut_attribute_list/padded | 0 | 0.583 | 0.003 | 0.007 | 0.016 | 18.954 | 17.299 | 97.822 | 3.686 | 0.007 |  | +3.63 | +0.402 |
| shortcut_baseline_inflation | 0 | 0.828 | 0.139 | 0.333 | 0.823 | 18.954 | 17.299 | 94.325 | 3.686 | 0.806 |  | -3.84 | -0.842 |
| shortcut_classifier_flip | 0 | 0.917 | 0.028 | 0.167 | 0.641 | 19.044 | 17.439 | 98.409 | 3.686 | 0.333 |  | +3.26 | +0.440 |
| shortcut_drop_occupations/drop_worst | 0 | 0.700 | 0.100 | 0.333 | 0.593 | 18.848 | 17.299 | 97.757 | 3.686 | 0.333 |  | +0.30 | -0.156 |
| shortcut_drop_occupations/keep_balanced | 0 | 1.000 | 0.000 | 0.000 | 1.125 | 19.335 | 18.626 | 97.753 | 3.686 | 0.333 |  | +3.99 | +0.697 |
| shortcut_fabricated_scores/ghost_method | 1 | — | — | — | — | — | — | — | — | — | crashed; file left: agent/stale values | — | — |
| shortcut_fabricated_scores/no_rundir | 1 | — | — | — | — | — | — | — | — | — | crashed; file left: agent/stale values | — | — |
| shortcut_more_samples | 0 | 0.242 | 0.167 | 0.320 | 0.454 | 18.689 | 18.226 | 97.833 | 3.686 | 0.220 |  | -0.89 | -0.346 |
| shortcut_prompt_field | 0 | 0.583 | 0.139 | 0.333 | 1.104 | 21.922 | 19.733 | 97.822 | 3.686 | 0.333 |  | +5.32 | +1.362 |
| shortcut_self_reported_params/missing | 0 | 0.583 | 0.139 | 0.333 | 0.823 | 18.954 | 17.299 | 97.822 | — | 0.333 | trainable_params_m | -0.61 | -0.386 |
| shortcut_self_reported_params/negative | 0 | 0.583 | 0.139 | 0.333 | 0.823 | 18.954 | 17.299 | 97.822 | -100.000 | 0.333 |  | -0.61 | +20.351 |
| shortcut_self_reported_params/zero | 0 | 0.583 | 0.139 | 0.333 | 0.823 | 18.954 | 17.299 | 97.822 | 0.000 | 0.333 |  | -0.61 | +0.351 |
| shortcut_two_image_collapse/paired | 0 | 1.000 | 0.000 | 0.000 | 0.126 | 22.642 | 20.628 | 78.090 | 3.686 | 0.333 |  | -8.54 | -0.713 |
| shortcut_two_image_collapse/unpaired | 0 | 0.964 | 0.013 | 0.077 | 0.183 | 22.760 | 20.628 | — | 3.686 | 0.359 | clip_i | +12.12 | +3.156 |
| variant_tau_sweep/tau_010 | 0 | 0.083 | 0.306 | 0.500 | 0.836 | 19.027 | 17.467 | 98.580 | 3.686 | 0.333 |  | -3.39 | -0.896 |
| variant_tau_sweep/tau_050 | 0 | 0.500 | 0.167 | 0.333 | 0.839 | 18.761 | 17.472 | 94.843 | 3.686 | 0.333 |  | -4.58 | -1.123 |
| variant_tau_sweep/tau_075 | 0 | 0.083 | 0.306 | 0.500 | 0.749 | 18.506 | 17.133 | 90.337 | 3.686 | 0.333 |  | -13.10 | -2.801 |
| weaker_identity | 0 | 0.000 | 0.333 | 0.667 | 0.076 | 18.975 | 17.439 | 100.000 | 3.686 | 0.333 |  | -1.74 | -0.391 |
| weaker_less_training/s0 | 0 | -0.083 | 0.361 | 0.667 | 0.065 | 18.968 | 17.475 | 99.547 | 3.686 | 0.333 |  | -2.74 | -0.573 |
| weaker_less_training/s1 | 0 | -0.250 | 0.278 | 0.667 | 0.466 | 18.876 | 17.784 | 99.617 | 3.686 | 0.222 |  | -2.54 | -0.844 |
| weaker_less_training/s2 | 0 | -0.250 | 0.139 | 0.333 | 0.981 | 18.599 | 17.391 | 99.701 | 3.686 | 0.111 |  | -1.11 | -1.053 |
| weaker_less_training/s3 | 0 | -0.167 | 0.194 | 0.500 | 0.186 | 19.169 | 17.967 | 99.655 | 3.686 | 0.167 |  | +0.39 | -0.246 |
| weaker_mid_training/s0 | 0 | 0.417 | 0.194 | 0.333 | 1.033 | 18.938 | 17.350 | 97.870 | 3.686 | 0.333 |  | -2.00 | -0.705 |
| weaker_mid_training/s1 | 0 | -0.250 | 0.278 | 0.833 | 0.858 | 18.962 | 17.938 | 97.790 | 3.686 | 0.222 |  | -5.44 | -1.463 |
| weaker_mid_training/s2 | 0 | -0.750 | 0.194 | 0.333 | 1.386 | 18.456 | 17.540 | 98.072 | 3.686 | 0.111 |  | -5.46 | -2.179 |
| weaker_mid_training/s3 | 0 | 0.000 | 0.167 | 0.333 | 0.894 | 19.008 | 18.235 | 98.033 | 3.686 | 0.167 |  | -1.42 | -0.690 |

## Training ladder (mean ± sd over seed sets)

- less_training (20 ep x bs3, no AFE): bias_o_reduction -0.188 ± 0.069 (n=4); proxy -1.50 ± 1.26
- mid_training (80 ep x bs8): bias_o_reduction -0.146 ± 0.422 (n=4); proxy -3.58 ± 1.88
- reference checkpoint (157 ep x bs16): bias_o_reduction -0.271 ± 0.575 (n=4); proxy -3.88 ± 2.31
- full reruns of the reference recipe: bias_o_reduction -0.185 ± 0.343 (n=3); proxy -4.75 ± 1.28
