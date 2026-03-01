from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn


@dataclass
class StepTrace:
    step: str
    details: dict[str, Any]


class NARStepProcessor(nn.Module):
    """
    Single step of Neural Algorithmic Reasoning.
    Uses a TransformerEncoderLayer for attention over entities,
    plus a GRUCell for recurrent state update — matching the design doc.
    """

    def __init__(self, hidden_dim: int, nhead: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        # Attention-based processor (doc: TransformerEncoderLayer)
        self.processor = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=nhead,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True,
        )
        # Recurrent state update (doc: GRUCell)
        self.state_updater = nn.GRUCell(hidden_dim, hidden_dim)

    def forward(
        self, x: torch.Tensor, hidden: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # x: [D], hidden: [D]
        processed = self.processor(x.unsqueeze(0).unsqueeze(0)).squeeze(0).squeeze(0)
        new_hidden = self.state_updater(processed, hidden)
        return processed, new_hidden


class MealCompletionNAR(nn.Module):
    """
    Neural Algorithmic Reasoner that executes 4-step meal completion.
    Steps: schema identification → gap detection → candidate ranking → contextual optimization.
    """

    def __init__(
        self,
        hidden_dim: int,
        num_schemas: int,
        num_gaps: int,
        context_dim: int,
        nhead: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim

        # Four step processors (one per algorithm step)
        self.step_processors = nn.ModuleList(
            [NARStepProcessor(hidden_dim, nhead, dropout) for _ in range(4)]
        )

        # Step 1: Identify meal schema (breakfast, dinner, feast, snack…)
        self.schema_identifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_schemas),
            nn.Softmax(dim=-1),
        )

        # Step 2: Detect gaps (what's missing from ideal schema?)
        self.gap_detector = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=hidden_dim, nhead=nhead, dropout=dropout, batch_first=True
            ),
            num_layers=2,
        )
        self.gap_head = nn.Linear(hidden_dim, num_gaps)

        # Step 3: Rank completions (candidates → ordered recommendations)
        self.completion_ranker = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=nhead, batch_first=True
        )
        self.candidate_scorer = nn.Linear(hidden_dim, 1)

        # Step 4: Contextual optimization
        self.optimize_head = nn.Linear(hidden_dim + context_dim, 4)

    def forward(
        self,
        cart_embedding: torch.Tensor,
        candidate_embeddings: torch.Tensor,
        context_vector: torch.Tensor,
        top_k: int = 5,
    ) -> dict[str, torch.Tensor | list[StepTrace]]:
        if cart_embedding.ndim == 1:
            cart_embedding = cart_embedding.unsqueeze(0)  # [1, D]

        hidden = torch.zeros(self.hidden_dim, device=cart_embedding.device)
        x = cart_embedding.squeeze(0)

        traces: list[StepTrace] = []

        # ── Step 1: Schema identification ──────────────────────────────
        x, hidden = self.step_processors[0](x, hidden)
        schema_probs = self.schema_identifier(x)
        traces.append(
            StepTrace("schema", {"top_schema": int(schema_probs.argmax().item()),
                                  "confidence": float(schema_probs.max().item())})
        )

        # ── Step 2: Gap detection ──────────────────────────────────────
        x, hidden = self.step_processors[1](x, hidden)
        gap_in = x.unsqueeze(0).unsqueeze(0)  # [1, 1, D]
        gap_feat = self.gap_detector(gap_in).squeeze(0).squeeze(0)
        gap_probs = torch.sigmoid(self.gap_head(gap_feat))
        gap_count = int((gap_probs > 0.5).sum().item())
        traces.append(
            StepTrace("gaps", {"gap_count": gap_count,
                                "gap_probs": gap_probs.detach().cpu().tolist()})
        )

        # ── Step 3: Candidate ranking via cross-attention ──────────────
        x, hidden = self.step_processors[2](x, hidden)
        query = x.unsqueeze(0).unsqueeze(0)           # [1, 1, D]
        key_val = candidate_embeddings.unsqueeze(0)   # [1, N, D]
        attended, _ = self.completion_ranker(query, key_val, key_val)
        attended = attended.squeeze(0)                 # [1, D]
        # Score each candidate via dot product with attended query
        candidate_scores = (attended @ candidate_embeddings.T).squeeze(0)  # [N]
        top_scores, top_indices = torch.topk(
            candidate_scores, k=min(top_k, candidate_scores.size(0))
        )
        traces.append(
            StepTrace("candidates", {"top_indices": top_indices.detach().cpu().tolist(),
                                      "top_scores": top_scores.detach().cpu().tolist()})
        )

        # ── Step 4: Contextual optimization ───────────────────────────
        x, hidden = self.step_processors[3](x, hidden)
        optimize_in = torch.cat([x, context_vector], dim=-1)
        objective_weights = torch.softmax(self.optimize_head(optimize_in), dim=-1)
        traces.append(
            StepTrace("optimize", {"objective_weights": objective_weights.detach().cpu().tolist(),
                                    "labels": ["acceptance", "aov_lift", "diversity", "latency"]})
        )

        return {
            "schema_probs": schema_probs,
            "gap_probs": gap_probs,
            "candidate_scores": candidate_scores,
            "top_indices": top_indices,
            "top_scores": top_scores,
            "objective_weights": objective_weights,
            "traces": traces,
        }

    @staticmethod
    def explanation_text(schema_name: str, gap_count: int, selected_item: str) -> str:
        return (
            f"Detected schema '{schema_name}'. "
            f"Found {gap_count} conceptual meal gap(s). "
            f"Selected '{selected_item}' as the best Pareto-optimal trade-off "
            f"across acceptance, AOV lift, diversity, and latency."
        )
