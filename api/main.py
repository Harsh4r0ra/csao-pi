from __future__ import annotations

import asyncio
from typing import Any

import torch
from fastapi import FastAPI, HTTPException, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.config import CONFIG
from src.data.dataset import MockMealDataset
from src.models.mkg import MealKnowledgeGraph
from src.models.nar import MealCompletionNAR
from src.models.pareto import ParetoOptimalController


app = FastAPI(title="CSAO-π API", version="0.2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ComposeRequest(BaseModel):
    cart_items: list[str] = Field(default_factory=list)
    context: str = "dinner_feast"
    top_k: int = Field(default=5, ge=1, le=20)


# Context → 4-dim vector used as preference seed for the Pareto controller
CONTEXT_VECTORS: dict[str, torch.Tensor] = {
    "lunch_rush":   torch.tensor([0.35, 0.20, 0.15, 0.30]),  # acceptance, speed priority
    "dinner_feast": torch.tensor([0.40, 0.30, 0.20, 0.10]),  # AOV and completeness
    "budget_mode":  torch.tensor([0.25, 0.45, 0.20, 0.10]),  # value priority
}


def get_context_vector(context: str) -> torch.Tensor:
    return CONTEXT_VECTORS.get(context, CONTEXT_VECTORS["dinner_feast"]).float()


STATE: dict[str, Any] = {}


@app.on_event("startup")
def build_state() -> None:
    dataset = MockMealDataset()
    model_cfg = CONFIG.model

    flavor = dataset.flavor_tensor()
    mkg = MealKnowledgeGraph(
        num_nodes=len(dataset.dishes),
        hidden_dim=model_cfg.hidden_dim,
        num_relations=model_cfg.num_relations,
        flavor_dim=flavor.size(1),
        num_schemas=model_cfg.num_schemas,
    )
    nar = MealCompletionNAR(
        hidden_dim=model_cfg.hidden_dim,
        num_schemas=model_cfg.num_schemas,
        num_gaps=model_cfg.num_gaps,
        context_dim=model_cfg.context_dim,
        dropout=model_cfg.dropout,
    )
    pareto = ParetoOptimalController(
        hidden_dim=model_cfg.hidden_dim,
        context_dim=model_cfg.context_dim,
    )

    node_ids, edge_index, edge_type = dataset.to_graph_tensors()
    node_repr = mkg(node_ids, edge_index, edge_type, flavor)

    STATE.update(
        {
            "dataset": dataset,
            "mkg": mkg,
            "nar": nar,
            "pareto": pareto,
            "node_repr": node_repr,
        }
    )


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/dishes")
def list_dishes() -> dict[str, Any]:
    dataset: MockMealDataset = STATE["dataset"]
    return {
        "dishes": [
            {"id": d.dish_id, "name": d.name, "role": d.role, "cuisine": d.cuisine}
            for d in dataset.dishes
        ]
    }


@app.post("/recommend")
def recommend(payload: ComposeRequest) -> dict[str, Any]:
    dataset: MockMealDataset = STATE["dataset"]
    nar: MealCompletionNAR = STATE["nar"]
    pareto: ParetoOptimalController = STATE["pareto"]
    node_repr: torch.Tensor = STATE["node_repr"]

    cart_ids = dataset.ids_from_names(payload.cart_items)
    if not cart_ids:
        raise HTTPException(status_code=400, detail="No known dishes in cart_items.")

    candidate_ids = dataset.candidate_ids(cart_ids)
    if not candidate_ids:
        raise HTTPException(status_code=400, detail="No candidates available (cart is full?).")

    candidate_emb = node_repr[candidate_ids]
    cart_emb = node_repr[cart_ids].mean(dim=0)
    ctx = get_context_vector(payload.context)

    # NAR 4-step execution
    nar_out = nar(cart_emb, candidate_emb, ctx, top_k=payload.top_k)

    # Pareto multi-objective evaluation and selection
    objective_scores = pareto.predict_objectives(candidate_emb, cart_emb, ctx)
    best_local_idx, frontier = pareto.select(objective_scores, ctx)

    # Build recommendation list (NAR-ranked)
    ranked_local_indices = nar_out["top_indices"].tolist()
    frontier_set = set(frontier.tolist())
    recommendations = []
    for local_idx in ranked_local_indices:
        global_id = candidate_ids[local_idx]
        obj_row = objective_scores[local_idx].tolist()
        recommendations.append(
            {
                "dish_id": global_id,
                "name": dataset.dish_name(global_id),
                "role": dataset.dish_role(global_id),
                "candidate_score": float(nar_out["candidate_scores"][local_idx].item()),
                "on_pareto_frontier": local_idx in frontier_set,
                "objectives": {
                    "acceptance": round(obj_row[0], 3),
                    "aov_lift":   round(obj_row[1], 3),
                    "diversity":  round(obj_row[2], 3),
                    "latency":    round(obj_row[3], 3),
                },
            }
        )

    best_global_id = candidate_ids[best_local_idx]
    top_schema_idx = int(nar_out["schema_probs"].argmax().item())
    gap_count = int((nar_out["gap_probs"] > 0.5).sum().item())

    # Enrich trace with human-readable labels
    traces = [{"step": t.step, "details": t.details} for t in nar_out["traces"]]

    return {
        "cart": payload.cart_items,
        "context": payload.context,
        "schema": f"schema_{top_schema_idx}",
        "gap_count": gap_count,
        "recommendations": recommendations,
        "selected": {
            "dish_id": best_global_id,
            "name": dataset.dish_name(best_global_id),
            "role": dataset.dish_role(best_global_id),
        },
        "trace": traces,
        "explanation": nar.explanation_text(
            f"schema_{top_schema_idx}",
            gap_count,
            dataset.dish_name(best_global_id),
        ),
        "pareto_frontier_size": int(frontier.numel()),
    }


@app.websocket("/ws/trace")
async def ws_trace(socket: WebSocket) -> None:
    """Stream NAR execution trace step-by-step over WebSocket."""
    await socket.accept()
    try:
        while True:
            payload = await socket.receive_json()
            req = ComposeRequest(**payload)
            result = recommend(req)
            for event in result["trace"]:
                await socket.send_json(event)
                await asyncio.sleep(0.15)
            await socket.send_json({"step": "final", "details": result["selected"]})
    except Exception:
        await socket.close()
