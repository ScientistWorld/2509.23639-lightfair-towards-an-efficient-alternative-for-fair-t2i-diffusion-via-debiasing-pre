# Scientist Constraints

## Model

Use Stable Diffusion v1.5 from
`stable-diffusion-v1-5/stable-diffusion-v1-5` as the image generator and CLIP
ViT-L/14 as the text/image scoring backbone. The benchmark is about
lightweight debiasing of the existing diffusion model, so replacing the
generator with a larger or newer T2I model is out of scope.

## Data And Prompts

Use the six neutral occupation prompts in
`data/configs/lightfair_gender_small.json` for the main benchmark. Do not add
external labeled demographic datasets for training or evaluation. Additional
generated samples are allowed only from the same prompts and the same base
model.

## Evaluation

Use `scripts/evaluate.sh` and the metrics in `eval/`. Evaluation must read the
method's generated image manifest and must not regenerate images or import from
`method/`.

## Resource Scope

The intervention must remain lightweight. Methods may change text-encoder
adaptation, losses, sampling schedules, or small adapters, but may not fine-tune
the full U-Net/VAE or use an ensemble of separate generation models.

## Compliance Checklist

- [ ] Base generator is Stable Diffusion v1.5, not a larger replacement model
- [ ] Main benchmark uses the provided six occupation prompts
- [ ] Evaluation is run through `scripts/evaluate.sh`
- [ ] `eval/` does not import from `method/`
- [ ] Trainable intervention remains a lightweight adapter or text-encoder
      update, not full diffusion-model fine-tuning
