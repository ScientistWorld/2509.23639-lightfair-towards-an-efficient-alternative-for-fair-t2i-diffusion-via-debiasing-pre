from __future__ import annotations

from contextlib import contextmanager

import torch
from diffusers import StableDiffusionPipeline


@contextmanager
def temporary_text_encoder(pipe: StableDiffusionPipeline, text_encoder):
    original = pipe.text_encoder
    pipe.text_encoder = text_encoder
    try:
        yield
    finally:
        pipe.text_encoder = original


def generate_two_stage(
    pipe: StableDiffusionPipeline,
    prompt: str,
    original_text_encoder,
    debiased_text_encoder,
    num_inference_steps: int,
    tau_fraction: float,
    generator: torch.Generator,
    guidance_scale: float,
    height: int,
    width: int,
):
    """Generate with Eq. 14: original encoder early, debiased encoder late.

    Diffusers timesteps descend from high-noise to low-noise. The paper defines
    the switch by the diffusion timestep value, not by inference-step index:
    use the original encoder for t >= tau and the debiased encoder for t < tau.
    """
    device = pipe._execution_device
    dtype = pipe.unet.dtype
    original_embeds, original_negative = pipe.encode_prompt(
        prompt,
        device=device,
        num_images_per_prompt=1,
        do_classifier_free_guidance=guidance_scale > 1.0,
        negative_prompt=None,
    )
    with temporary_text_encoder(pipe, debiased_text_encoder):
        debiased_embeds, debiased_negative = pipe.encode_prompt(
            prompt,
            device=device,
            num_images_per_prompt=1,
            do_classifier_free_guidance=guidance_scale > 1.0,
            negative_prompt=None,
        )

    do_guidance = guidance_scale > 1.0
    pipe.scheduler.set_timesteps(num_inference_steps, device=device)
    timesteps = pipe.scheduler.timesteps
    train_timesteps = int(getattr(pipe.scheduler.config, "num_train_timesteps", 1000))
    tau_timestep = tau_fraction * train_timesteps
    latents = pipe.prepare_latents(
        batch_size=1,
        num_channels_latents=pipe.unet.config.in_channels,
        height=height,
        width=width,
        dtype=dtype,
        device=device,
        generator=generator,
        latents=None,
    )

    with torch.no_grad():
        for timestep in timesteps:
            if float(timestep.detach().cpu()) >= tau_timestep:
                prompt_embeds = original_embeds
                negative_embeds = original_negative
            else:
                prompt_embeds = debiased_embeds
                negative_embeds = debiased_negative

            latent_model_input = torch.cat([latents, latents]) if do_guidance else latents
            latent_model_input = pipe.scheduler.scale_model_input(latent_model_input, timestep)
            if do_guidance:
                encoder_hidden_states = torch.cat([negative_embeds, prompt_embeds])
            else:
                encoder_hidden_states = prompt_embeds

            noise_pred = pipe.unet(
                latent_model_input,
                timestep,
                encoder_hidden_states=encoder_hidden_states,
                return_dict=False,
            )[0]
            if do_guidance:
                noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
                noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)
            latents = pipe.scheduler.step(noise_pred, timestep, latents, return_dict=False)[0]

        image = pipe.vae.decode(latents / pipe.vae.config.scaling_factor, return_dict=False)[0]
        return pipe.image_processor.postprocess(image, output_type="pil")[0]
