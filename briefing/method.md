# Paper's Method

LightFair debiases Stable Diffusion by fine-tuning only the CLIP text encoder
with LoRA. The U-Net and VAE remain frozen.

For each occupation and protected attribute, the method generates
attribute-conditioned images using the current text encoder. A CLIP image
encoder maps these images to normalized embeddings and forms one centroid per
attribute. Before centroid calculation, LightFair applies adaptive foreground
extraction: prompt-guided CLIP patch salience highlights the person/occupation
foreground and reduces background influence.

The LoRA text encoder embeds the neutral prompt and the attribute-conditioned
prompts. Training minimizes three distance constraints:

- equalized-odds loss: the neutral text embedding should have equal cosine
  distance to every attribute image centroid;
- equalized-quality loss: each attribute text embedding should have equal
  distance to its corresponding attribute image centroid;
- regularization: the neutral embedding should remain close to the mean
  attribute centroid.

The total objective is `loss_o + lambda1 * loss_q + lambda2 * loss_reg`, using
the paper defaults `lambda1 = 1` and `lambda2 = 0.1`. The main paper setting
uses text-encoder LoRA rank 50, AdamW with weight decay 0.01, CFG scale 7.5,
batch size 50, and 160 epochs.

At inference time LightFair uses two-stage text guidance. Early denoising steps
use the original text encoder, while later denoising steps use the debiased
text encoder. The paper recommends a switch at `tau = 0.75 * T`; this
workspace records a reduced-scale tau sweep and defaults to the best validated
setting for the small benchmark.
