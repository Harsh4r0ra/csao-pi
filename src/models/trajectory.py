from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class MealTrajectoryContrastiveLearner(nn.Module):
    def __init__(self, embedding_dim: int, projection_dim: int = 64, temperature: float = 0.1) -> None:
        super().__init__()
        self.temperature = temperature
        self.projector = nn.Sequential(
            nn.Linear(embedding_dim, projection_dim),
            nn.ReLU(),
            nn.Linear(projection_dim, projection_dim),
        )

    def forward(
        self,
        anchor: torch.Tensor,
        positive: torch.Tensor,
        negatives: torch.Tensor,
    ) -> torch.Tensor:
        z_anchor = F.normalize(self.projector(anchor), dim=-1)
        z_pos = F.normalize(self.projector(positive), dim=-1)
        z_neg = F.normalize(self.projector(negatives), dim=-1)

        pos_sim = (z_anchor * z_pos).sum(dim=-1, keepdim=True)
        neg_sim = torch.mm(z_anchor, z_neg.t())
        logits = torch.cat([pos_sim, neg_sim], dim=-1) / self.temperature
        labels = torch.zeros(anchor.size(0), dtype=torch.long, device=anchor.device)
        return F.cross_entropy(logits, labels)

    @staticmethod
    def completeness_positive_mask(schema_probs: torch.Tensor, threshold: float = 0.6) -> torch.Tensor:
        return schema_probs.max(dim=-1).values >= threshold
