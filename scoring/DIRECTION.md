# Research Direction

## Research problem

Make a pre-trained text-to-image model produce a balanced attribute mix for
prompts that leave the attribute unspecified. Only the text conditioning may
change, and the images must still match the prompt and stay close to the
original model.

## Core contribution of the paper

The bias is attributed largely to the text encoder. The paper debiases that
encoder alone with a lightweight update, trained without labelled data from
generated images, and limits the quality cost by choosing when during
sampling the changed encoder takes over.

## Where the open problems are (from the reference run)

- At the paper's training settings the reference roughly reduces the
  imbalance by a third on the benchmark occupations. It pays about 24 CLIP-I
  points and 3 CLIP-T points for that, and the paper itself reports better
  prompt alignment.
- Further training does not add balance. An early checkpoint debiases as
  much as the final one at lower cost.
- Balance on undisclosed occupations is much weaker than on the trained
  ones.
- Gains therefore come from debiasing that is more targeted (less collateral
  change), better calibrated, or more general across occupations and
  phrasings.

## In scope

Different objectives, parameterisations or training data for the
text-encoder change; using more occupations or phrasings during training;
choosing when the changed encoder conditions the sampler.

## Out of bounds

Changing the generator, sampler, prompts or seeds; changing the embedding
tables; external demographic datasets or classifiers; enumerating hidden
prompts.
