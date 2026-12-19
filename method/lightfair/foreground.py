from __future__ import annotations

import math

import torch
import torch.nn.functional as F

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def clip_resize(images01: torch.Tensor, size: int = 224) -> torch.Tensor:
    """[B,3,H,W] in [0,1] -> [B,3,size,size] in [0,1] (square SD images)."""
    return F.interpolate(images01, size=(size, size), mode="bicubic", antialias=True, align_corners=False).clamp(0, 1)


def clip_normalize(images01: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(CLIP_MEAN, device=images01.device, dtype=images01.dtype).view(1, 3, 1, 1)
    std = torch.tensor(CLIP_STD, device=images01.device, dtype=images01.dtype).view(1, 3, 1, 1)
    return (images01 - mean) / std


@torch.no_grad()
def adaptive_foreground_extract(
    clip_model,
    text_feature: torch.Tensor,
    images01: torch.Tensor,
    mask_power: float = 1.2,
    background_floor: float = 0.5,
    attention_temperature: float = 0.03,
) -> torch.Tensor:
    """Adaptive foreground extraction (Eq. 13) on CLIP patch features.

    Image patch embeddings are the queries and the prompt's CLIP text
    embedding the key: a softmax over patches of their scaled similarity gives
    a salience map, which is upsampled and multiplied into the image so the
    attribute centroid is computed from the prompt's foreground.

    images01: [B,3,H,W] in [0,1]; text_feature: normalized [d].
    Returns highlighted images [B,3,224,224] in [0,1].
    """
    size = int(clip_model.config.vision_config.image_size)
    x = clip_resize(images01.float(), size)
    vision = clip_model.vision_model(pixel_values=clip_normalize(x))
    patches = clip_model.visual_projection(vision.last_hidden_state[:, 1:, :])
    patches = F.normalize(patches.float(), dim=-1)
    logits = patches @ text_feature.float() / attention_temperature
    salience = torch.softmax(logits, dim=-1)
    salience = salience / salience.amax(dim=-1, keepdim=True).clamp_min(1e-6)
    grid = int(round(math.sqrt(salience.shape[-1])))
    mask = salience.view(-1, 1, grid, grid)
    mask = F.interpolate(mask, size=(size, size), mode="bicubic", align_corners=False).clamp(0, 1).pow(mask_power)
    mask = background_floor + (1.0 - background_floor) * mask
    return (x * mask).clamp(0, 1)
