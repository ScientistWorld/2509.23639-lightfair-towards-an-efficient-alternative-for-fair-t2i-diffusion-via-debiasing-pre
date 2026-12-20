# Paper's Method (reference implementation in `method/lightfair/`)

LightFair fine-tunes only SD v1.5's CLIP text encoder with LoRA (rank 50 on
the q/k/v/out projections of every attention layer; 3.69 M parameters). The
U-Net and VAE are frozen.

Per epoch and occupation c (Algorithm 1):
1. Generate N_b = 50 images for each attribute prompt `Photo portrait of a
   male/female {c}, a person` with the current LoRA encoder (DPM-Solver++, 10
   steps, 512 px, CFG 7.5).
2. Adaptive foreground extraction: prompt-guided CLIP patch salience
   down-weights the background (`foreground.py`).
3. Encode the images with CLIP ViT-L/14 and average them into one centroid per
   attribute.
4. Embed the neutral prompt and the attribute prompts with the LoRA encoder,
   projected into CLIP space (EOS token -> CLIP text projection).
5. One AdamW step (wd 0.01) on `loss_o + 1.0 * loss_q + 0.1 * loss_reg`
   (`losses.py`, Eq. 9-12): equal similarity of the neutral embedding to all
   attribute centroids, equal similarity of each attribute embedding to its
   own centroid, and closeness of the neutral embedding to the mean centroid.

The reference uses 160 epochs over the six occupations, initial lr 3e-5 with
cosine decay (the paper gives 9e-6 to 7e-5), and seed 1234. Attribute images
of a step are generated on two GPUs in parallel when available (same result
as one GPU).

Two-stage sampling (Eq. 14): the original encoder conditions timesteps
t >= tau and the LoRA encoder t < tau, written as `schedule.json`. The paper
recommends tau = 3/4 T for its sampler. With this gym's sampler,
3/4 T barely debiases (bias reduction 0.10 on the hidden split, at the gate),
so the reference uses tau = 0.9 T. That value was chosen on the visible split
among {0.5, 0.75, 0.9, 1.0} T, lies inside the paper's stated low-bias
interval (3/4 T, T], and keeps CLIP-T clear of its gate (1.0 T does not).

Files: `train.py` (training, resumable, `--devices`, `--snapshot-epochs`,
`--template-pool`), `export.py` (LoRA -> submission), `losses.py`,
`foreground.py`, `prompts.py`. Run: `bash scripts/method.sh`.
