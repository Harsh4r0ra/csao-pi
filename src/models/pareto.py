from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class ParetoOptimalController(nn.Module):
    """
    Multi-objective Pareto controller.
    Evaluates candidates on 4 objectives: acceptance, aov_lift, diversity, latency.
    Outputs context-dependent selection from the Pareto frontier.
    """

    OBJECTIVES = ["acceptance", "aov_lift", "diversity", "latency"]

    def __init__(self, hidden_dim: int, context_dim: int) -> None:
        super().__init__()

        # Separate objective heads (as per design doc)
        self.objective_heads = nn.ModuleDict(
            {
                "acceptance": nn.Linear(hidden_dim, 1),   # Will user add?
                "aov_lift":   nn.Linear(hidden_dim, 1),   # Revenue impact
                "diversity":  nn.Linear(hidden_dim, 8),   # Category coverage → pooled
            }
        )
        # Latency is treated as a fixed normalised score (no learned head needed)

        # Context-dependent preference weighting (doc: preference_net)
        self.preference_net = nn.Sequential(
            nn.Linear(context_dim, context_dim * 4),
            nn.ReLU(),
            nn.Linear(context_dim * 4, len(self.OBJECTIVES)),
        )

    # ------------------------------------------------------------------
    # Objective prediction
    # ------------------------------------------------------------------

    def predict_objectives(
        self,
        candidate_embeddings: torch.Tensor,              # [N, D]
        cart_embedding: torch.Tensor,                    # [D]
        context_vector: torch.Tensor,                    # [C]  (unused here, kept for API compat)
    ) -> torch.Tensor:                                   # [N, 4]
        acc  = torch.sigmoid(self.objective_heads["acceptance"](candidate_embeddings))   # [N,1]
        aov  = torch.sigmoid(self.objective_heads["aov_lift"](candidate_embeddings))     # [N,1]
        div_ = torch.sigmoid(self.objective_heads["diversity"](candidate_embeddings))    # [N,8]
        div  = div_.mean(dim=-1, keepdim=True)                                          # [N,1]
        lat  = torch.full((candidate_embeddings.size(0), 1), 0.5,
                          device=candidate_embeddings.device)                            # [N,1]
        return torch.cat([acc, aov, div, lat], dim=-1)  # [N, 4]

    # ------------------------------------------------------------------
    # Pareto frontier computation
    # ------------------------------------------------------------------

    @staticmethod
    def pareto_frontier(scores: torch.Tensor) -> torch.Tensor:
        """Return indices of Pareto-efficient candidates (higher is better on all objectives)."""
        is_efficient = torch.ones(scores.size(0), dtype=torch.bool, device=scores.device)
        for i in range(scores.size(0)):
            if not is_efficient[i]:
                continue
            dominated_by_i = (scores[i] >= scores).all(dim=1) & (scores[i] > scores).any(dim=1)
            is_efficient[dominated_by_i] = False
            is_efficient[i] = True
        return torch.where(is_efficient)[0]

    # ------------------------------------------------------------------
    # Context-aware preference weighting
    # ------------------------------------------------------------------

    def get_context_preferences(self, context_vector: torch.Tensor) -> torch.Tensor:
        """
        Generate context-dependent objective weights.
        E.g. lunch_rush → acceptance; dinner_feast → aov_lift.
        """
        return F.softmax(self.preference_net(context_vector), dim=-1)

    # ------------------------------------------------------------------
    # Select optimal point from Pareto frontier
    # ------------------------------------------------------------------

    def select(
        self,
        objective_scores: torch.Tensor,    # [N, 4]
        context_vector: torch.Tensor,      # [C]
    ) -> tuple[int, torch.Tensor]:
        """
        Select the Pareto-optimal candidate best matching current context.
        Returns (global_index, frontier_indices).
        """
        frontier = self.pareto_frontier(objective_scores)
        preference_weights = self.get_context_preferences(context_vector)
        frontier_scores = objective_scores[frontier]
        utility = (frontier_scores * preference_weights.unsqueeze(0)).sum(dim=-1)
        best_local = torch.argmax(utility).item()
        best_global = frontier[best_local].item()
        return best_global, frontier
