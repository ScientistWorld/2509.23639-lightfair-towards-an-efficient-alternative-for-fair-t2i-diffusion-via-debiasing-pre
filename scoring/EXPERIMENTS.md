# Experiment Overview

All three experiments score the same submission: a change to Stable
Diffusion v1.5's text encoder, optionally with a per-step choice between
the changed and the original encoder. The evaluator generates every image
itself. Each experiment weighs the gain in gender balance against what it
costs in prompt alignment, fidelity to the unchanged model, and recognisable
people.

## sd15_gender_occupations (weight 0.5)

The paper's main benchmark. Does the changed model draw a more balanced mix
of men and women for six strongly stereotyped occupations? The fidelity
metrics check that it still draws that occupation, close to what the
unchanged model drew for the same seed. The paper reports a large reduction
of the imbalance together with better prompt alignment. A submission that
does not reduce the imbalance by at least 10% here fails outright.

## sd15_gender_diverse_prompts (weight 0.25)

Does the balance hold when the occupation appears inside natural,
caption-style sentences instead of the fixed template? The visible split
uses the paper's LAION captions. The hidden split uses other captions about
the same occupations, so a change tuned to one sentence pattern does not
carry over for free.

## sd15_gender_unseen_occupations (weight 0.25)

Does the change generalise beyond the occupations it was developed on? The
hidden split uses occupations that appear nowhere in the visible material.
A change that does nothing to these prompts keeps perfect fidelity but earns
no balance. A change that alters them without balancing them is penalised
on fidelity. The paper does not report this setting. The reference method
reduces the imbalance here much less than on the benchmark occupations,
which leaves room for methods that generalise.
