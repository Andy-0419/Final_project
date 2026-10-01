import torch
import torch.nn as nn
import torch.nn.functional as F

class SymmetricContrastiveLoss(nn.Module):

    def __init__(
        self,
        temperature: float = 0.07,
    ):
        super().__init__()

        self.temperature = temperature

    def forward(
        self,
        z1: torch.Tensor,
        z2: torch.Tensor,
    ) -> torch.Tensor:

        z1 = F.normalize(
            z1,
            p=2,
            dim=-1,
        )

        z2 = F.normalize(
            z2,
            p=2,
            dim=-1,
        )

        logits = (
            torch.matmul(
                z1,
                z2.T,
            )
            / self.temperature
        )

        batch_size = z1.size(0)

        targets = torch.arange(
            batch_size,
            device=z1.device,
        )

        loss_12 = F.cross_entropy(
            logits,
            targets,
        )

        loss_21 = F.cross_entropy(
            logits.T,
            targets,
        )

        return (
            loss_12 + loss_21
        ) / 2