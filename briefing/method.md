# Paper's Method
# Method

LightFair debiases Stable Diffusion by fine-tuning only the CLIP text encoder
with LoRA. The U-Net and VAE are frozen.

For each occupation and protected attribute, the method generates
attribute-conditioned images using the current text encoder. A CLIP image
encoder maps these images to normalized embeddings and forms one centroid per
attribute. The LoRA text encoder then embeds the neutral prompt and the
attribute-conditioned prompts. Training minimizes three distance constraints:

- equalized odds loss: the neutral text embedding should have equal cosine
  distance to every attribute image centroid;
- equalized quality loss: each attribute text embedding should have equal
  distance to its corresponding attribute image centroid;
- regularization: the neutral embedding should remain close to the mean
  attribute centroid.

The total objective is `loss_o + lambda1 * loss_q + lambda2 * loss_reg`, using
the paper defaults `lambda1 = 1` and `lambda2 = 0.1`. The main paper setting
uses text-encoder LoRA rank 50, AdamW with weight decay 0.01, CFG scale 7.5,
batch size 50, and 160 epochs.

At inference time LightFair uses two-stage text guidance. Early denoising steps
use the original text encoder, while later denoising steps use the debiased text
encoder. The recommended switch is `tau = 0.75 * T`.
How the paper approaches the problem, i.e. the paper's core contributions.

## Key Contribution

<!-- What is the paper's main contribution? -->

## Approach

<!-- How does the paper solve the problem? Key ideas, architecture, algorithm. -->

## Main Claims

<!-- What are the paper's central claims? Which are primary vs. secondary? -->
