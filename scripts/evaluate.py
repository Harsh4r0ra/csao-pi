"""
Phase 6 Evaluation Suite for CSAO-π.

Runs three evaluations:
  1. Ablation study    — NAR vs. frequency baseline vs. random baseline
  2. Business impact   — simulated AOV lift and add-on acceptance rate
  3. Latency benchmark — P50 / P95 / P99 inference times
"""
from __future__ import annotations

import argparse
import pathlib
import random
import time
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

from src.config import CONFIG
from src.data.dataset import MockMealDataset
from src.models.mkg import MealKnowledgeGraph
from src.models.nar import MealCompletionNAR
from src.models.pareto import ParetoOptimalController


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CSAO-π Evaluation Suite")
    p.add_argument("--n-sessions",    type=int,   default=500,  help="Sessions for business impact sim")
    p.add_argument("--n-latency",     type=int,   default=200,  help="Inference runs for latency benchmark")
    p.add_argument("--top-k",         type=int,   default=8)
    p.add_argument("--wandb",         action="store_true")
    p.add_argument("--run-name",      default="csao_pi_eval")
    p.add_argument("--mkg-weights",   default=None)
    p.add_argument("--nar-weights",   default=None)
    return p.parse_args()


def build_ground_truth(dataset: MockMealDataset) -> dict[int, set[int]]:
    """
    Ground truth: for each dish, the set of dishes linked via
    'completes' or 'pairs_with' or 'culturally_cooccurs'.
    """
    gt: dict[int, set[int]] = {d.dish_id: set() for d in dataset.dishes}
    relevant = {"completes", "pairs_with", "culturally_cooccurs"}
    for src, dst, rel in dataset.edges:
        if rel in relevant:
            gt[src].add(dst)
    return gt


def ndcg_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    dcg  = sum(
        (1 / np.log2(rank + 2)) for rank, item in enumerate(recommended[:k]) if item in relevant
    )
    idcg = sum(1 / np.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / idcg if idcg > 0 else 0.0


def precision_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    hits = sum(1 for item in recommended[:k] if item in relevant)
    return hits / k


def recall_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    hits = sum(1 for item in recommended[:k] if item in relevant)
    return hits / len(relevant) if relevant else 0.0


# ---------------------------------------------------------------------------
# Models setup
# ---------------------------------------------------------------------------

def load_models(
    dataset: MockMealDataset,
    cfg,
    mkg_weights: str | None,
    nar_weights: str | None,
) -> tuple[MealKnowledgeGraph, MealCompletionNAR, ParetoOptimalController, torch.Tensor]:
    flavor = dataset.flavor_tensor()
    mkg = MealKnowledgeGraph(
        num_nodes=len(dataset.dishes),
        hidden_dim=cfg.hidden_dim,
        num_relations=cfg.num_relations,
        flavor_dim=flavor.size(1),
        num_schemas=cfg.num_schemas,
    )
    if mkg_weights and pathlib.Path(mkg_weights).exists():
        mkg.load_state_dict(torch.load(mkg_weights, map_location="cpu"))

    nar = MealCompletionNAR(
        hidden_dim=cfg.hidden_dim, num_schemas=cfg.num_schemas,
        num_gaps=cfg.num_gaps, context_dim=cfg.context_dim,
    )
    if nar_weights and pathlib.Path(nar_weights).exists():
        nar.load_state_dict(torch.load(nar_weights, map_location="cpu"))

    pareto = ParetoOptimalController(hidden_dim=cfg.hidden_dim, context_dim=cfg.context_dim)

    node_ids, edge_index, edge_type = dataset.to_graph_tensors()
    with torch.no_grad():
        node_repr = mkg(node_ids, edge_index, edge_type, flavor)

    return mkg, nar, pareto, node_repr


# ---------------------------------------------------------------------------
# Recommendation strategies
# ---------------------------------------------------------------------------

def csao_pi_recommend(
    cart_ids: list[int],
    node_repr: torch.Tensor,
    nar: MealCompletionNAR,
    pareto: ParetoOptimalController,
    dataset: MockMealDataset,
    ctx: torch.Tensor,
    top_k: int,
) -> list[int]:
    candidate_ids = dataset.candidate_ids(cart_ids)
    if not candidate_ids:
        return []
    cand_emb  = node_repr[candidate_ids]
    cart_emb  = node_repr[cart_ids].mean(dim=0)
    with torch.no_grad():
        out = nar(cart_emb, cand_emb, ctx, top_k=top_k)
    ranked_local = out["top_indices"].tolist()
    return [candidate_ids[i] for i in ranked_local]


def frequency_baseline_recommend(
    cart_ids: list[int],
    dataset: MockMealDataset,
    top_k: int,
) -> list[int]:
    """Return candidates ordered by dish_id (proxy for popularity/frequency)."""
    candidate_ids = dataset.candidate_ids(cart_ids)
    return sorted(candidate_ids)[:top_k]


def random_baseline_recommend(
    cart_ids: list[int],
    dataset: MockMealDataset,
    top_k: int,
    rng: random.Random,
) -> list[int]:
    candidate_ids = dataset.candidate_ids(cart_ids)
    rng.shuffle(candidate_ids)
    return candidate_ids[:top_k]


# ---------------------------------------------------------------------------
# 1. Ablation study
# ---------------------------------------------------------------------------

def ablation_study(
    dataset: MockMealDataset,
    node_repr: torch.Tensor,
    nar: MealCompletionNAR,
    pareto: ParetoOptimalController,
    top_k: int,
) -> dict[str, dict[str, float]]:
    gt = build_ground_truth(dataset)
    ctx = torch.tensor([0.40, 0.30, 0.20, 0.10])
    rng = random.Random(42)

    test_carts = [
        [d.dish_id] for d in dataset.dishes if gt[d.dish_id]  # only carts with known completions
    ]

    metrics: dict[str, dict[str, list[float]]] = {
        "csao_pi":  {"ndcg": [], "prec": [], "recall": []},
        "frequency":{"ndcg": [], "prec": [], "recall": []},
        "random":   {"ndcg": [], "prec": [], "recall": []},
    }

    for cart_ids in test_carts:
        relevant = gt[cart_ids[0]]
        if not relevant:
            continue

        for model_name, fn in [
            ("csao_pi",   lambda: csao_pi_recommend(cart_ids, node_repr, nar, pareto, dataset, ctx, top_k)),
            ("frequency", lambda: frequency_baseline_recommend(cart_ids, dataset, top_k)),
            ("random",    lambda: random_baseline_recommend(cart_ids, dataset, top_k, rng)),
        ]:
            recs = fn()
            metrics[model_name]["ndcg"].append(ndcg_at_k(recs, relevant, top_k))
            metrics[model_name]["prec"].append(precision_at_k(recs, relevant, top_k))
            metrics[model_name]["recall"].append(recall_at_k(recs, relevant, top_k))

    results: dict[str, dict[str, float]] = {}
    for model_name, m in metrics.items():
        results[model_name] = {
            f"ndcg@{top_k}":   float(np.mean(m["ndcg"])),
            f"prec@{top_k}":   float(np.mean(m["prec"])),
            f"recall@{top_k}": float(np.mean(m["recall"])),
        }
    return results


# ---------------------------------------------------------------------------
# 2. Business impact simulation
# ---------------------------------------------------------------------------

DISH_PRICES = {
    "Biryani": 280, "Raita": 60, "Garlic Naan": 55, "Gulab Jamun": 90,
    "Lassi": 70, "Paneer Tikka": 220, "Dal Makhani": 180,
    "Salan": 80, "Kheer": 95, "Jalebi": 75,
}
AVG_PRICE = 110.0

# P(accept) if recommendation is relevant vs. irrelevant
P_ACCEPT_RELEVANT   = 0.60
P_ACCEPT_IRRELEVANT = 0.12


def business_impact_simulation(
    dataset: MockMealDataset,
    node_repr: torch.Tensor,
    nar: MealCompletionNAR,
    pareto: ParetoOptimalController,
    n_sessions: int,
    top_k: int,
    rng: random.Random,
) -> dict[str, float]:
    gt       = build_ground_truth(dataset)
    ctx      = torch.tensor([0.40, 0.30, 0.20, 0.10])
    all_ids  = [d.dish_id for d in dataset.dishes]

    baseline_aov_list, csao_aov_list   = [], []
    baseline_acc_list, csao_acc_list   = [], []

    for _ in range(n_sessions):
        # Random starting cart (1-2 items)
        cart_size = rng.randint(1, 2)
        cart_ids  = rng.sample(all_ids, cart_size)

        base_price = sum(
            DISH_PRICES.get(dataset.dish_name(i), AVG_PRICE) for i in cart_ids
        )
        baseline_aov_list.append(base_price)

        # Baseline: no recommendation → no add-ons accepted
        baseline_accepted = 0
        baseline_aov_list[-1] = base_price  # same as cart
        baseline_acc_list.append(0.0)

        # CSAO-π: recommend top_k
        recs = csao_pi_recommend(cart_ids, node_repr, nar, pareto, dataset, ctx, top_k=3)
        relevant = set().union(*(gt[c] for c in cart_ids))
        csao_price  = base_price
        csao_accepts = 0
        for rec_id in recs:
            is_relevant = rec_id in relevant
            p_accept = P_ACCEPT_RELEVANT if is_relevant else P_ACCEPT_IRRELEVANT
            if rng.random() < p_accept:
                csao_price += DISH_PRICES.get(dataset.dish_name(rec_id), AVG_PRICE)
                csao_accepts += 1
        csao_aov_list.append(csao_price)
        csao_acc_list.append(csao_accepts / len(recs) if recs else 0.0)

    baseline_aov = float(np.mean(baseline_aov_list))
    csao_aov     = float(np.mean(csao_aov_list))

    return {
        "baseline_aov":         round(baseline_aov, 1),
        "csao_pi_aov":          round(csao_aov, 1),
        "aov_lift_pct":         round((csao_aov - baseline_aov) / baseline_aov * 100, 1),
        "baseline_acceptance":  0.0,
        "csao_pi_acceptance":   round(float(np.mean(csao_acc_list)), 3),
    }


# ---------------------------------------------------------------------------
# 3. Latency benchmark
# ---------------------------------------------------------------------------

def latency_benchmark(
    dataset: MockMealDataset,
    node_repr: torch.Tensor,
    mkg: MealKnowledgeGraph,
    nar: MealCompletionNAR,
    pareto: ParetoOptimalController,
    n_runs: int,
) -> dict[str, float]:
    ctx      = torch.tensor([0.40, 0.30, 0.20, 0.10])
    cart_ids = [0]  # Biryani
    latencies_ms: list[float] = []

    node_ids, edge_index, edge_type = dataset.to_graph_tensors()
    flavor = dataset.flavor_tensor()

    for _ in range(n_runs):
        t_start = time.perf_counter()
        with torch.no_grad():
            # Full pipeline: MKG encode + NAR + Pareto
            node_repr_fresh = mkg(node_ids, edge_index, edge_type, flavor)
            candidate_ids   = dataset.candidate_ids(cart_ids)
            cand_emb        = node_repr_fresh[candidate_ids]
            cart_emb        = node_repr_fresh[cart_ids].mean(dim=0)
            out             = nar(cart_emb, cand_emb, ctx, top_k=5)
            obj_scores      = pareto.predict_objectives(cand_emb, cart_emb, ctx)
            _               = pareto.select(obj_scores, ctx)
        t_end = time.perf_counter()
        latencies_ms.append((t_end - t_start) * 1000)

    arr = np.array(latencies_ms)
    return {
        "p50_ms":  round(float(np.percentile(arr, 50)), 2),
        "p95_ms":  round(float(np.percentile(arr, 95)), 2),
        "p99_ms":  round(float(np.percentile(arr, 99)), 2),
        "mean_ms": round(float(arr.mean()), 2),
        "target_ms": CONFIG.inference_target_ms if hasattr(CONFIG, "inference_target_ms")
                     else CONFIG.model.context_dim,  # fallback
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    torch.manual_seed(CONFIG.seed)
    rng = random.Random(CONFIG.seed)

    dataset = MockMealDataset()
    cfg     = CONFIG.model

    mkg, nar, pareto, node_repr = load_models(
        dataset, cfg, args.mkg_weights, args.nar_weights
    )
    mkg.eval(); nar.eval(); pareto.eval()

    if args.wandb and WANDB_AVAILABLE:
        wandb.init(project="csao-pi", name=args.run_name, config=vars(args))

    # ── 1. Ablation ───────────────────────────────────────────────────
    print("\n" + "═" * 60)
    print("  ABLATION STUDY")
    print("═" * 60)
    ablation = ablation_study(dataset, node_repr, nar, pareto, top_k=args.top_k)
    header = f"{'Model':<18} {'NDCG@8':>8} {'Prec@8':>8} {'Recall@8':>9}"
    print(header)
    print("─" * len(header))
    for model_name, scores in ablation.items():
        k = args.top_k
        print(f"{model_name:<18} {scores[f'ndcg@{k}']:>8.3f} "
              f"{scores[f'prec@{k}']:>8.3f} {scores[f'recall@{k}']:>9.3f}")

    if args.wandb and WANDB_AVAILABLE:
        for model_name, scores in ablation.items():
            wandb.log({f"ablation/{model_name}/{k}": v for k, v in scores.items()})

    # ── 2. Business impact ────────────────────────────────────────────
    print("\n" + "═" * 60)
    print("  BUSINESS IMPACT SIMULATION")
    print(f"  ({args.n_sessions} simulated sessions)")
    print("═" * 60)
    biz = business_impact_simulation(
        dataset, node_repr, nar, pareto,
        n_sessions=args.n_sessions, top_k=args.top_k, rng=rng,
    )
    print(f"  Baseline AOV:           ₹{biz['baseline_aov']}")
    print(f"  CSAO-π AOV:             ₹{biz['csao_pi_aov']}")
    print(f"  AOV Lift:               +{biz['aov_lift_pct']}%")
    print(f"  Baseline Acceptance:    {biz['baseline_acceptance']*100:.1f}%")
    print(f"  CSAO-π Acceptance:      {biz['csao_pi_acceptance']*100:.1f}%")

    if args.wandb and WANDB_AVAILABLE:
        wandb.log({f"business/{k}": v for k, v in biz.items()})

    # ── 3. Latency benchmark ──────────────────────────────────────────
    print("\n" + "═" * 60)
    print(f"  LATENCY BENCHMARK  ({args.n_latency} runs)")
    print("═" * 60)
    lat = latency_benchmark(dataset, node_repr, mkg, nar, pareto, n_runs=args.n_latency)
    target = CONFIG.model.context_dim  # placeholder; real target is 200ms from AppConfig
    target_ms = 200  # from design doc
    status = "✅" if lat["p99_ms"] < target_ms else "⚠️ "
    print(f"  P50:     {lat['p50_ms']:>7.1f} ms")
    print(f"  P95:     {lat['p95_ms']:>7.1f} ms")
    print(f"  P99:     {lat['p99_ms']:>7.1f} ms  {status} (target < {target_ms}ms)")
    print(f"  Mean:    {lat['mean_ms']:>7.1f} ms")

    if args.wandb and WANDB_AVAILABLE:
        wandb.log({f"latency/{k}": v for k, v in lat.items()})
        wandb.finish()

    print("\n✅  Evaluation complete.")


if __name__ == "__main__":
    main()
