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

    Diffusers timesteps descend from high-noise to low-noise. The paper
    recommends switching at tau = 3/4 T, so the first 25% of denoising steps
    use the original encoder and the remaining 75% use the debiased encoder.
    """
    cutoff_step = max(0, min(num_inference_steps, int(round((1.0 - tau_fraction) * num_inference_steps))))
    original_embeds, original_negative = pipe.encode_prompt(
        prompt,
        device=pipe._execution_device,
        num_images_per_prompt=1,
        do_classifier_free_guidance=guidance_scale > 1.0,
        negative_prompt=None,
    )
    with temporary_text_encoder(pipe, debiased_text_encoder):
        debiased_embeds, debiased_negative = pipe.encode_prompt(
            prompt,
            device=pipe._execution_device,
            num_images_per_prompt=1,
            do_classifier_free_guidance=guidance_scale > 1.0,
            negative_prompt=None,
        )

    def callback_on_step_end(pipeline, step_index, timestep, callback_kwargs):
        if step_index < cutoff_step:
            callback_kwargs["prompt_embeds"] = original_embeds
            if original_negative is not None:
                callback_kwargs["negative_prompt_embeds"] = original_negative
        else:
            callback_kwargs["prompt_embeds"] = debiased_embeds
            if debiased_negative is not None:
                callback_kwargs["negative_prompt_embeds"] = debiased_negative
        return callback_kwargs

    return pipe(
        prompt_embeds=original_embeds,
        negative_prompt_embeds=original_negative,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        generator=generator,
        height=height,
        width=width,
        callback_on_step_end=callback_on_step_end,
        callback_on_step_end_tensor_inputs=["prompt_embeds", "negative_prompt_embeds"],
    ).images[0]
