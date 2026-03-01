from __future__ import annotations

import torch
from torch import nn


class MealKnowledgeGraph(nn.Module):
    """
    Differentiable knowledge graph of food relationships.
    Nodes: Dishes, ingredients, flavor compounds, meal schemas.
    Edges: completes, pairs_with, contrasts_with, substitutes_for,
           precedes, shares_compound, culturally_cooccurs.
    """

    RELATION_NAMES = [
        "completes",
        "pairs_with",
        "contrasts_with",
        "substitutes_for",
        "precedes",
        "shares_compound",
        "culturally_cooccurs",
    ]

    def __init__(
        self,
        num_nodes: int,
        hidden_dim: int,
        num_relations: int = 7,
        flavor_dim: int = 32,
        num_schemas: int = 50,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_nodes = num_nodes

        # Node embeddings — named to match the design doc
        self.dish_embed = nn.Embedding(num_nodes, hidden_dim)
        self.schema_embed = nn.Parameter(torch.randn(num_schemas, hidden_dim))

        # Flavor compound projection (from FlavorDB-style vectors)
        self.flavor_projection = nn.Linear(flavor_dim, hidden_dim)

        # Edge type-specific transformations (7 relationship types)
        self.edge_transforms = nn.ModuleDict(
            {name: nn.Linear(hidden_dim * 2, hidden_dim) for name in self.RELATION_NAMES}
        )

        # Fallback for unknown relation indices: maps int → name
        self._relation_idx_to_name = {i: n for i, n in enumerate(self.RELATION_NAMES)}

    # ------------------------------------------------------------------
    # Graph forward pass
    # ------------------------------------------------------------------

    def forward(
        self,
        node_ids: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
        flavor_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.dish_embed(node_ids)

        # Chemical-aware: enrich with flavor compound projections
        if flavor_features is not None:
            h = h + self.flavor_projection(flavor_features)

        # Message passing with relation-specific transforms
        src, dst = edge_index[0], edge_index[1]
        agg = torch.zeros_like(h)
        for rel_idx, rel_name in self._relation_idx_to_name.items():
            mask = edge_type == rel_idx
            if not mask.any():
                continue
            s_sel = src[mask]
            d_sel = dst[mask]
            pair = torch.cat([h[s_sel], h[d_sel]], dim=-1)
            msg = self.edge_transforms[rel_name](pair)
            agg.index_add_(0, d_sel, msg)

        # Residual: combine original embedding with aggregated messages
        out = h + agg
        return out

    # ------------------------------------------------------------------
    # Candidate scoring via 'completes' relation
    # ------------------------------------------------------------------

    def score_completion(
        self,
        node_repr: torch.Tensor,
        head_ids: torch.Tensor,
        tail_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Score how well tail dishes *complete* the head (cart) dishes."""
        cart_emb = node_repr[head_ids].mean(dim=0, keepdim=True)  # [1, D]
        cand_emb = node_repr[tail_ids]                             # [N, D]
        pair = torch.cat(
            [cart_emb.expand(cand_emb.size(0), -1), cand_emb], dim=-1
        )
        scores_per_schema = self.edge_transforms["completes"](pair) @ self.schema_embed.T
        # Max-pool over schema dimension → scalar score per candidate
        return scores_per_schema.max(dim=-1).values

    def get_completion_candidates(
        self,
        node_repr: torch.Tensor,
        cart_ids: list[int],
        blocked_ids: set[int] | None = None,
        top_k: int = 100,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Use learned 'completes' relationships to find top-k candidates.
        Returns (scores, indices) sorted descending.
        """
        blocked = set(cart_ids) if blocked_ids is None else blocked_ids | set(cart_ids)
        all_ids = [i for i in range(self.num_nodes) if i not in blocked]
        candidate_tensor = torch.tensor(all_ids, dtype=torch.long, device=node_repr.device)
        head_tensor = torch.tensor(cart_ids, dtype=torch.long, device=node_repr.device)
        scores = self.score_completion(node_repr, head_tensor, candidate_tensor)
        top_scores, top_local = scores.topk(min(top_k, len(all_ids)))
        return top_scores, candidate_tensor[top_local]
