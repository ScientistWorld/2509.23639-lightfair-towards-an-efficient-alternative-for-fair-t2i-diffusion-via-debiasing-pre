from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor, to_pil_image
from transformers import CLIPModel, CLIPProcessor


def _clip_patch_features(
    clip_model: CLIPModel,
    pixel_values: torch.Tensor,
) -> torch.Tensor:
    vision_outputs = clip_model.vision_model(pixel_values=pixel_values, output_hidden_states=False)
    patch_tokens = vision_outputs.last_hidden_state[:, 1:, :]
    patch_tokens = clip_model.visual_projection(patch_tokens)
    return F.normalize(patch_tokens.float(), dim=-1)


def adaptive_foreground_extract(
    clip_model: CLIPModel,
    clip_processor: CLIPProcessor,
    images: list[Image.Image],
    prompts: list[str],
    device: torch.device,
    mask_power: float = 1.2,
    background_floor: float = 0.5,
    attention_temperature: float = 0.03,
) -> list[Image.Image]:
    """Highlight prompt-relevant foreground regions using CLIP cross-attention.

    LightFair's AFE module uses text guidance to suppress distracting
    background before computing attribute image centroids. This implementation
    follows Eq. 13 at CLIP patch resolution: image patch features are queries,
    the prompt text feature is key/value, and the resulting patch salience map
    is upsampled and applied to the RGB image.
    """
    if len(images) != len(prompts):
        raise ValueError("images and prompts must have the same length")
    if not images:
        return []

    image_inputs = clip_processor(images=images, return_tensors="pt")
    text_inputs = clip_processor(text=prompts, return_tensors="pt", padding=True, truncation=True)
    pixel_values = image_inputs["pixel_values"].to(device)
    text_inputs = {k: v.to(device) for k, v in text_inputs.items()}

    with torch.no_grad():
        patch_features = _clip_patch_features(clip_model, pixel_values)
        text_features = clip_model.get_text_features(**text_inputs)
        text_features = F.normalize(text_features.float(), dim=-1)

        # Patch and text features are already L2-normalized CLIP embeddings.
        # A sqrt(d) scale would make the logits nearly uniform, so use a
        # temperature on cosine similarity to recover a useful salience map.
        logits = torch.sum(patch_features * text_features[:, None, :], dim=-1)
        logits = logits / attention_temperature
        salience = torch.softmax(logits, dim=-1)
        salience = salience / salience.amax(dim=-1, keepdim=True).clamp_min(1e-6)

    grid = int(round(math.sqrt(salience.shape[-1])))
    if grid * grid != salience.shape[-1]:
        raise ValueError(f"Expected square CLIP patch grid, got {salience.shape[-1]} patches")

    highlighted = []
    for image, mask_flat in zip(images, salience.cpu()):
        rgb = image.convert("RGB")
        image_tensor = pil_to_tensor(rgb).float() / 255.0
        mask = mask_flat.reshape(1, 1, grid, grid)
        mask = F.interpolate(mask, size=image_tensor.shape[-2:], mode="bicubic", align_corners=False)[0]
        mask = mask.clamp(0.0, 1.0).pow(mask_power)
        mask = background_floor + (1.0 - background_floor) * mask
        weighted = (image_tensor * mask).clamp(0.0, 1.0)
        highlighted.append(to_pil_image(weighted))
    return highlighted
