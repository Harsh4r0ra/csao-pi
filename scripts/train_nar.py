"""Behavior-cloning training for the Neural Algorithmic Reasoner (NAR)."""
from __future__ import annotations

import argparse
import pathlib
import time

import torch
import torch.nn.functional as F
from torch.utils.data import random_split

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

from src.config import CONFIG
from src.data.dataset import MockMealDataset
from src.data.trajectory_sampler import build_bc_dataset_from_mock
from src.models.mkg import MealKnowledgeGraph
from src.models.nar import MealCompletionNAR


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Behavior-cloning trainer for NAR")
    p.add_argument("--epochs",       type=int,   default=50)
    p.add_argument("--lr",           type=float, default=3e-4)
    p.add_argument("--wandb",        action="store_true")
    p.add_argument("--run-name",     default="nar_bc_train")
    p.add_argument("--mkg-weights",  default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(CONFIG.seed)
    cfg = CONFIG.model

    # ── MKG ───────────────────────────────────────────────────────────
    dataset = MockMealDataset()
    flavor  = dataset.flavor_tensor()
    mkg = MealKnowledgeGraph(
        num_nodes=len(dataset.dishes),
        hidden_dim=cfg.hidden_dim,
        num_relations=cfg.num_relations,
        flavor_dim=flavor.size(1),
        num_schemas=cfg.num_schemas,
    )
    if args.mkg_weights and pathlib.Path(args.mkg_weights).exists():
        mkg.load_state_dict(torch.load(args.mkg_weights, map_location="cpu"))
        print(f"Loaded MKG weights from {args.mkg_weights}")

    node_ids, edge_index, edge_type = dataset.to_graph_tensors()
    with torch.no_grad():
        node_repr = mkg(node_ids, edge_index, edge_type, flavor)  # [N, D]

    # ── Pre-build vectorised training pairs ───────────────────────────
    # We use a simplified vectorised approach: all candidates share the
    # full node_repr, and each sample is (cart_emb, target_global_id).
    # Loss: cross-entropy of NAR candidate_scores where all non-cart nodes
    # are candidates and target is the ground-truth next item index.
    bc_dataset = build_bc_dataset_from_mock(node_repr)
    n_total    = len(bc_dataset)
    val_size   = max(1, int(0.1 * n_total))
    train_size = n_total - val_size
    train_ds, val_ds = random_split(bc_dataset, [train_size, val_size])
    print(f"Dataset: {train_size} train / {val_size} val samples")

    # Pre-extract cart embeddings and target indices for fast iteration
    def extract(indices):
        carts, targets = [], []
        for idx in indices:
            s = bc_dataset[idx]
            carts.append(s["cart_emb"])
            targets.append(s["target_idx"].item())
        return torch.stack(carts), targets  # [M, D], [M]

    train_cart_embs, train_targets = extract(train_ds.indices)
    val_cart_embs,   val_targets   = extract(val_ds.indices)

    # ── NAR ───────────────────────────────────────────────────────────
    nar = MealCompletionNAR(
        hidden_dim=cfg.hidden_dim,
        num_schemas=cfg.num_schemas,
        num_gaps=cfg.num_gaps,
        context_dim=cfg.context_dim,
        dropout=cfg.dropout,
    )
    optimizer = torch.optim.Adam(nar.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    ctx = torch.tensor([0.40, 0.30, 0.20, 0.10])

    # Use full node_repr as shared candidate pool (simpler + faster)
    all_cand_emb = node_repr  # [N, D]

    if args.wandb and WANDB_AVAILABLE:
        wandb.init(project="csao-pi", name=args.run_name, config=vars(args))

    print(f"\nBehavior-cloning NAR for {args.epochs} epochs…")
    best_val_loss = float("inf")
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        # ── Train: one pass over all cart embeddings ───────────────────
        nar.train()
        optimizer.zero_grad()
        train_losses = []
        for i, (cart_emb, target_idx) in enumerate(zip(train_cart_embs, train_targets)):
            out = nar(cart_emb, all_cand_emb, ctx, top_k=all_cand_emb.size(0))
            scores = out["candidate_scores"]        # [N]
            loss = F.cross_entropy(
                scores.unsqueeze(0),
                torch.tensor([target_idx])
            )
            train_losses.append(loss)
        train_loss_tensor = torch.stack(train_losses).mean()
        train_loss_tensor.backward()
        torch.nn.utils.clip_grad_norm_(nar.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        train_loss = train_loss_tensor.item()

        # ── Validate ───────────────────────────────────────────────────
        nar.eval()
        val_losses = []
        correct_at_3 = 0
        with torch.no_grad():
            for cart_emb, target_idx in zip(val_cart_embs, val_targets):
                out = nar(cart_emb, all_cand_emb, ctx, top_k=3)
                scores = out["candidate_scores"]
                val_losses.append(
                    F.cross_entropy(scores.unsqueeze(0), torch.tensor([target_idx])).item()
                )
                if target_idx in out["top_indices"].tolist():
                    correct_at_3 += 1
        val_loss = sum(val_losses) / len(val_losses)
        prec3 = correct_at_3 / len(val_cart_embs)

        if epoch % 10 == 0 or epoch == 1:
            elapsed = time.time() - t0
            print(f"  Epoch {epoch:3d}/{args.epochs}  "
                  f"train={train_loss:.4f}  val={val_loss:.4f}  "
                  f"Prec@3={prec3:.3f}  ({elapsed:.1f}s)")

        if args.wandb and WANDB_AVAILABLE:
            wandb.log({
                "epoch": epoch,
                "nar/train_loss": train_loss,
                "nar/val_loss":   val_loss,
                "nar/precision_at_3": prec3,
            })

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            pathlib.Path("data").mkdir(exist_ok=True)
            torch.save(nar.state_dict(), "data/nar_weights.pt")

    print(f"\nBest val loss: {best_val_loss:.4f}  ->  data/nar_weights.pt")
    if args.wandb and WANDB_AVAILABLE:
        wandb.finish()


if __name__ == "__main__":
    main()
