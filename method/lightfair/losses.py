import torch
import torch.nn.functional as F


def normalized_pooled_text(text_encoder, input_ids, attention_mask=None):
    outputs = text_encoder(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=False)
    if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
        pooled = outputs.pooler_output
    else:
        pooled = outputs.last_hidden_state[:, 0]
    return F.normalize(pooled.float(), dim=-1)


def lightfair_loss(text_emb, image_centroids, lambda_q: float, lambda_reg: float):
    """Compute Eq. 9-12 from LightFair on normalized CLIP-space embeddings.

    text_emb layout: [neutral, attr_0, ..., attr_A]
    image_centroids layout: [attr_0, ..., attr_A]
    The paper writes cosine distance but Algorithm 1 forms a normalized
    similarity matrix. We minimize the standard deviation of similarities;
    that is equivalent for equal-distance constraints.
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
