"""LightFair training with one fix: the text embedding fed to the distance
losses is projected into CLIP's joint space.

method/lightfair/losses.py::normalized_pooled_text uses the SD text encoder's
pooled EOS state *before* CLIP's text_projection, while the image centroids are
CLIP get_image_features (after visual_projection). SD v1.5's text encoder is
CLIP ViT-L/14's text tower, so applying that CLIP model's text_projection gives
the CLIP text embedding the paper's Algorithm 1 compares against image
centroids. Everything else is method/lightfair/train.py unchanged.
"""
import sys

import torch
import torch.nn.functional as F
from transformers import CLIPModel

sys.path.insert(0, "/home/user")
import method.lightfair.train as T  # noqa: E402

_clip = CLIPModel.from_pretrained("data/downloads/clip-vit-large-patch14", local_files_only=True)
_W = _clip.text_projection.weight.detach().clone()
del _clip


def projected_pooled_text(text_encoder, input_ids, attention_mask=None):
    out = text_encoder(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=False)
    pooled = out.pooler_output
    w = _W.to(device=pooled.device, dtype=pooled.dtype)
    return F.normalize((pooled @ w.T).float(), dim=-1)


T.normalized_pooled_text = projected_pooled_text

if __name__ == "__main__":
    T.main()
