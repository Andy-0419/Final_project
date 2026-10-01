import torch
import torch.nn as nn

class SimCSELoss(nn.Module):

    def __init__(self, temperature=0.07):
        super().__init__()

        self.temperature = temperature
        self.criterion = nn.CrossEntropyLoss()

    def forward(self, z1, z2):

        logits = torch.matmul(
            z1,
            z2.T
        ) / self.temperature

        batch_size = z1.size(0)

        targets = torch.arange(
            batch_size,
            device=z1.device
        )

        loss_12 = self.criterion(
            logits,
            targets
        )

        loss_21 = self.criterion(
            logits.T,
            targets
        )

        return (loss_12 + loss_21) / 2