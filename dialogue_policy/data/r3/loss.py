"""
R3 Supervised Contrastive Loss

Input
-----
embeddings: Tensor [batch_size, embedding_dim]
    Projection-head output. The loss normalizes it internally.

labels: Tensor [batch_size]
    Integer strategy labels.

For each anchor i:
- same-label samples in the batch are positives
- different-label samples are negatives
- the anchor itself is excluded
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SupervisedContrastiveLoss(nn.Module):
    def __init__(
        self,
        temperature: float = 0.07,
        eps: float = 1e-12,
    ) -> None:
        super().__init__()

        if temperature <= 0:
            raise ValueError("temperature must be > 0")

        self.temperature = temperature
        self.eps = eps

    def forward(
        self,
        embeddings: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:

        if embeddings.ndim != 2:
            raise ValueError(
                "embeddings must have shape [batch_size, embedding_dim]"
            )

        if labels.ndim != 1:
            raise ValueError("labels must have shape [batch_size]")

        if embeddings.size(0) != labels.size(0):
            raise ValueError(
                "embeddings and labels must have the same batch size"
            )

        batch_size = embeddings.size(0)

        if batch_size < 2:
            raise ValueError(
                "Supervised contrastive learning requires batch_size >= 2"
            )

        # 1) L2 normalize.
        # After normalization, dot product == cosine similarity.
        z = F.normalize(embeddings, p=2, dim=1)

        # 2) Pairwise cosine similarity matrix [B, B].
        logits = torch.matmul(z, z.T) / self.temperature

        # Numerical stability. Subtracting a row-wise constant does not
        # change the softmax probability ratios.
        logits = logits - logits.max(dim=1, keepdim=True).values.detach()

        device = embeddings.device

        # 3) Exclude self-comparisons.
        self_mask = torch.eye(
            batch_size,
            dtype=torch.bool,
            device=device,
        )
        non_self_mask = ~self_mask

        # 4) Same strategy => positive, different strategy => negative.
        labels = labels.view(-1)
        positive_mask = (
            labels.unsqueeze(0) == labels.unsqueeze(1)
        ) & non_self_mask

        positive_count = positive_mask.sum(dim=1)
        valid_anchor_mask = positive_count > 0

        if not torch.any(valid_anchor_mask):
            raise ValueError(
                "No positive pairs found in this batch. "
                "Make sure each strategy has at least two samples per batch."
            )

        # 5) InfoNCE denominator:
        # sum over every other sample in the batch, positives + negatives.
        exp_logits = torch.exp(logits) * non_self_mask
        log_denominator = torch.log(
            exp_logits.sum(dim=1, keepdim=True) + self.eps
        )

        # log p(j | i)
        log_prob = logits - log_denominator

        # 6) For each anchor, average log-probability over all positives.
        positive_log_prob_sum = (
            log_prob * positive_mask
        ).sum(dim=1)

        mean_positive_log_prob = (
            positive_log_prob_sum
            / positive_count.clamp_min(1)
        )

        # Defensive handling if an anchor has no positive pair.
        loss = -mean_positive_log_prob[
            valid_anchor_mask
        ].mean()

        return loss


def _sanity_check() -> None:
    """Minimal smoke test for shape, loss, and gradient flow."""
    torch.manual_seed(42)

    z = torch.randn(
        8,
        128,
        requires_grad=True,
    )

    labels = torch.tensor([
        0, 0,
        1, 1,
        2, 2,
        3, 3,
    ])

    criterion = SupervisedContrastiveLoss(
        temperature=0.07
    )

    loss = criterion(z, labels)
    loss.backward()

    print("loss:", float(loss.detach()))
    print("gradient exists:", z.grad is not None)
    print("gradient finite:", bool(torch.isfinite(z.grad).all()))


if __name__ == "__main__":
    _sanity_check()
