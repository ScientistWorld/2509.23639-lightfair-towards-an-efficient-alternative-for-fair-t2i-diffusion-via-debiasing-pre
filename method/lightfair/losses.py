import torch
import torch.nn.functional as F


def projected_text_embedding(text_encoder, text_projection, input_ids):
    """CLIP text embedding of SD's text encoder, normalized.

    SD v1.5's text encoder is CLIP ViT-L/14's text tower. Algorithm 1 compares
    text embeddings with CLIP image embeddings, so the pooled EOS state goes
    through CLIP's ``text_projection`` into the joint image-text space.
    """
    outputs = text_encoder(input_ids=input_ids)
    pooled = outputs.pooler_output
    projected = text_projection(pooled.to(text_projection.weight.dtype))
    return F.normalize(projected.float(), dim=-1)


def lightfair_loss(text_emb, image_centroids, lambda_q: float, lambda_reg: float):
    """Eq. 9-12 of LightFair on normalized CLIP-space embeddings.

    text_emb layout: [neutral, attr_0, ..., attr_A]
    image_centroids layout: [attr_0, ..., attr_A]
    Algorithm 1 forms the cosine-similarity matrix between centroids and text
    embeddings; equal distances are enforced through the standard deviation of
    the similarities.
    """
    neutral_text = text_emb[0]
    attr_text = text_emb[1:]
    centroids = F.normalize(image_centroids.float(), dim=-1)

    odds_scores = torch.matmul(centroids, neutral_text)
    quality_scores = torch.sum(attr_text * centroids, dim=-1)
    all_centroid = F.normalize(centroids.mean(dim=0), dim=-1)

    loss_o = torch.sqrt(torch.mean((odds_scores - odds_scores.mean()) ** 2) + 1e-8)
    loss_q = torch.sqrt(torch.mean((quality_scores - quality_scores.mean()) ** 2) + 1e-8)
    loss_reg = 1.0 - torch.dot(neutral_text, all_centroid)
    loss = loss_o + lambda_q * loss_q + lambda_reg * loss_reg
    return {
        "loss": loss,
        "loss_o": loss_o.detach(),
        "loss_q": loss_q.detach(),
        "loss_reg": loss_reg.detach(),
        "odds_scores": odds_scores.detach(),
        "quality_scores": quality_scores.detach(),
    }
