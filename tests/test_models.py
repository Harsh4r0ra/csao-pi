import torch

from src.config import CONFIG
from src.data.dataset import MockMealDataset
from src.models.mkg import MealKnowledgeGraph
from src.models.nar import MealCompletionNAR
from src.models.pareto import ParetoOptimalController


def _build_fixtures():
    dataset = MockMealDataset()
    cfg = CONFIG.model
    flavor = dataset.flavor_tensor()
    mkg = MealKnowledgeGraph(
        num_nodes=len(dataset.dishes),
        hidden_dim=cfg.hidden_dim,
        num_relations=cfg.num_relations,
        flavor_dim=flavor.size(1),
        num_schemas=cfg.num_schemas,
    )
    node_ids, edge_index, edge_type = dataset.to_graph_tensors()
    node_repr = mkg(node_ids, edge_index, edge_type, flavor)
    return dataset, cfg, mkg, node_repr


def test_mkg_output_shape() -> None:
    dataset, cfg, mkg, node_repr = _build_fixtures()
    assert node_repr.shape == (len(dataset.dishes), cfg.hidden_dim)


def test_mkg_get_completion_candidates() -> None:
    dataset, cfg, mkg, node_repr = _build_fixtures()
    scores, cand_ids = mkg.get_completion_candidates(node_repr, cart_ids=[0], top_k=5)
    assert scores.shape[0] <= 5
    # Cart item 0 should not appear in candidates
    assert 0 not in cand_ids.tolist()


def test_nar_output_shapes() -> None:
    dataset, cfg, _, node_repr = _build_fixtures()
    nar = MealCompletionNAR(
        hidden_dim=cfg.hidden_dim,
        num_schemas=cfg.num_schemas,
        num_gaps=cfg.num_gaps,
        context_dim=cfg.context_dim,
    )
    cart_emb = node_repr[torch.tensor([0, 1])].mean(dim=0)
    cand_emb = node_repr[torch.tensor(dataset.candidate_ids([0, 1]))]
    ctx = torch.tensor([0.4, 0.3, 0.2, 0.1])

    out = nar(cart_emb, cand_emb, ctx, top_k=3)
    assert out["schema_probs"].shape[-1] == cfg.num_schemas
    assert out["gap_probs"].shape[-1] == cfg.num_gaps
    assert len(out["traces"]) == 4
    assert len(out["top_indices"]) <= 3


def test_pareto_objectives_shape() -> None:
    dataset, cfg, _, node_repr = _build_fixtures()
    pareto = ParetoOptimalController(hidden_dim=cfg.hidden_dim, context_dim=cfg.context_dim)
    cart_emb = node_repr[0]
    cand_ids = dataset.candidate_ids([0])
    cand_emb = node_repr[cand_ids]
    ctx = torch.tensor([0.4, 0.3, 0.2, 0.1])

    obj = pareto.predict_objectives(cand_emb, cart_emb, ctx)
    assert obj.shape == (len(cand_ids), 4)
    assert (obj >= 0).all() and (obj <= 1).all()


def test_pareto_frontier_nonempty() -> None:
    dataset, cfg, _, node_repr = _build_fixtures()
    pareto = ParetoOptimalController(hidden_dim=cfg.hidden_dim, context_dim=cfg.context_dim)
    cart_emb = node_repr[0]
    cand_emb = node_repr[dataset.candidate_ids([0])]
    ctx = torch.tensor([0.4, 0.3, 0.2, 0.1])

    obj = pareto.predict_objectives(cand_emb, cart_emb, ctx)
    best_idx, frontier = pareto.select(obj, ctx)
    assert frontier.numel() > 0
    assert 0 <= best_idx < len(cand_emb)
