"""Training loop for MKG via link-prediction (margin ranking loss)."""
from __future__ import annotations

import argparse
import random
import time

import torch
import torch.nn.functional as F

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

from src.config import CONFIG
from src.data.dataset import MockMealDataset
from src.data.parsers import FlavorDBParser
from src.models.mkg import MealKnowledgeGraph


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Meal Knowledge Graph")
    p.add_argument("--epochs",    type=int,   default=50)
    p.add_argument("--lr",        type=float, default=1e-3)
    p.add_argument("--margin",    type=float, default=1.0)
    p.add_argument("--wandb",     action="store_true", help="Enable Wandb logging")
    p.add_argument("--run-name",  default="mkg_train")
    return p.parse_args()


def corrupt_tail(
    tail: int,
    num_nodes: int,
    rng: random.Random,
    exclude: set[int],
) -> int:
    """Sample a random node that is not in the exclude set."""
    while True:
        neg = rng.randint(0, num_nodes - 1)
        if neg not in exclude:
            return neg


def main() -> None:
    args = parse_args()
    torch.manual_seed(CONFIG.seed)
    rng = random.Random(CONFIG.seed)

    # ── Data ──────────────────────────────────────────────────────────
    dataset = MockMealDataset()
    flavor_parser = FlavorDBParser(CONFIG.data.flavordb_path, flavor_dim=len(dataset.dishes[0].flavor))
    flavor_data = flavor_parser.load()

    # Build flavor tensor aligned to dish_ids
    flavor_dim = len(dataset.dishes[0].flavor)
    flavor_tensor = torch.zeros(len(dataset.dishes), flavor_dim)
    for dish in dataset.dishes:
        vec = flavor_data.get(dish.name.lower(), dish.flavor)
        flavor_tensor[dish.dish_id] = torch.tensor(vec[:flavor_dim])

    node_ids, edge_index, edge_type = dataset.to_graph_tensors()

    # ── Model ──────────────────────────────────────────────────────────
    cfg = CONFIG.model
    mkg = MealKnowledgeGraph(
        num_nodes=len(dataset.dishes),
        hidden_dim=cfg.hidden_dim,
        num_relations=cfg.num_relations,
        flavor_dim=flavor_dim,
        num_schemas=cfg.num_schemas,
    )
    optimizer = torch.optim.Adam(mkg.parameters(), lr=args.lr)

    # ── Wandb ──────────────────────────────────────────────────────────
    if args.wandb and WANDB_AVAILABLE:
        wandb.init(project="csao-pi", name=args.run_name, config=vars(args))
    elif args.wandb:
        print("[warn] wandb not installed — skipping Wandb logging.")

    # ── Edges as positive triples ──────────────────────────────────────
    # (src, dst, rel_idx)
    pos_triples = [
        (s, d, dataset.relation_map[r]) for s, d, r in dataset.edges
    ]
    num_nodes = len(dataset.dishes)

    print(f"Training MKG for {args.epochs} epochs on {len(pos_triples)} positive triples…")
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        mkg.train()
        optimizer.zero_grad()

        # Encode all nodes
        node_repr = mkg(node_ids, edge_index, edge_type, flavor_tensor)

        # Margin ranking loss over all positive triples
        total_loss = torch.tensor(0.0)
        for src, dst, rel in pos_triples:
            pos_score = mkg.score_completion(node_repr, torch.tensor([src]), torch.tensor([dst]))
            neg_tail  = corrupt_tail(dst, num_nodes, rng, exclude={dst})
            neg_score = mkg.score_completion(node_repr, torch.tensor([src]), torch.tensor([neg_tail]))
            loss = F.relu(args.margin - pos_score + neg_score)
            total_loss = total_loss + loss.mean()

        total_loss = total_loss / len(pos_triples)
        total_loss.backward()
        optimizer.step()

        if epoch % 10 == 0 or epoch == 1:
            elapsed = time.time() - t0
            print(f"  Epoch {epoch:4d}/{args.epochs}  loss={total_loss.item():.4f}  ({elapsed:.1f}s)")
            if args.wandb and WANDB_AVAILABLE:
                wandb.log({"epoch": epoch, "mkg/loss": total_loss.item()})

    # ── Validate: Biryani's top completions ───────────────────────────
    mkg.eval()
    with torch.no_grad():
        node_repr = mkg(node_ids, edge_index, edge_type, flavor_tensor)
        top_scores, top_cand_ids = mkg.get_completion_candidates(node_repr, cart_ids=[0], top_k=5)
        print("\nValidation — top completions for Biryani:")
        for score, cid in zip(top_scores.tolist(), top_cand_ids.tolist()):
            print(f"  {dataset.dish_name(cid):<20} score={score:.4f}")

    # ── Save model ─────────────────────────────────────────────────────
    save_path = "data/mkg_weights.pt"
    import pathlib; pathlib.Path("data").mkdir(exist_ok=True)
    torch.save(mkg.state_dict(), save_path)
    print(f"\nMKG weights saved → {save_path}")

    if args.wandb and WANDB_AVAILABLE:
        wandb.finish()


if __name__ == "__main__":
    main()
