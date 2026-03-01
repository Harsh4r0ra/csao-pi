"""Contrastive trajectory learning for meal trajectory encoder."""
from __future__ import annotations

import argparse
import pathlib
import time

import torch
from torch.utils.data import DataLoader

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

from src.config import CONFIG
from src.data.dataset import MockMealDataset
from src.data.trajectory_sampler import build_trajectory_dataset_from_mock
from src.models.mkg import MealKnowledgeGraph
from src.models.trajectory import MealTrajectoryContrastiveLearner


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Contrastive trajectory training")
    p.add_argument("--epochs",        type=int,   default=30)
    p.add_argument("--batch-size",    type=int,   default=8)
    p.add_argument("--lr",            type=float, default=1e-3)
    p.add_argument("--temperature",   type=float, default=0.1)
    p.add_argument("--num-negatives", type=int,   default=4)
    p.add_argument("--wandb",         action="store_true")
    p.add_argument("--run-name",      default="trajectory_contrastive")
    p.add_argument("--mkg-weights",   default=None)
    return p.parse_args()


def collate_triplets(batch: list[dict]) -> dict[str, torch.Tensor]:
    """Stack anchor and positive; stack all negatives into [B*K, D]."""
    anchors   = torch.stack([b["anchor"]   for b in batch])
    positives = torch.stack([b["positive"] for b in batch])
    negatives = torch.cat(  [b["negatives"] for b in batch], dim=0)
    return {"anchor": anchors, "positive": positives, "negatives": negatives}


def main() -> None:
    args = parse_args()
    torch.manual_seed(CONFIG.seed)
    cfg = CONFIG.model

    # ── MKG node representations ───────────────────────────────────────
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
        node_repr = mkg(node_ids, edge_index, edge_type, flavor)

    # ── Trajectory dataset ─────────────────────────────────────────────
    traj_dataset = build_trajectory_dataset_from_mock(node_repr, num_negatives=args.num_negatives)
    loader = DataLoader(
        traj_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_triplets,
    )
    print(f"Trajectory dataset: {len(traj_dataset)} samples, {len(loader)} batches/epoch")

    # ── Model ──────────────────────────────────────────────────────────
    learner = MealTrajectoryContrastiveLearner(
        embedding_dim=cfg.hidden_dim,
        projection_dim=64,
        temperature=args.temperature,
    )
    optimizer = torch.optim.Adam(learner.parameters(), lr=args.lr)

    # ── Wandb ──────────────────────────────────────────────────────────
    if args.wandb and WANDB_AVAILABLE:
        wandb.init(project="csao-pi", name=args.run_name, config=vars(args))

    # ── Completeness validation using schema probs ─────────────────────
    # We simulate schema_probs as uniform for mock data validation
    def completeness_accuracy() -> float:
        """
        Check that positive pairs score higher than negatives on average.
        """
        learner.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for batch in loader:
                b_size = batch["anchor"].size(0)
                import torch.nn.functional as F
                z_a = F.normalize(learner.projector(batch["anchor"]), dim=-1)
                z_p = F.normalize(learner.projector(batch["positive"]), dim=-1)
                # Sample one negative per anchor
                neg_per = batch["negatives"].size(0) // b_size
                z_n = F.normalize(learner.projector(batch["negatives"][:b_size]), dim=-1)
                pos_sim = (z_a * z_p).sum(dim=-1)
                neg_sim = (z_a * z_n).sum(dim=-1)
                correct += (pos_sim > neg_sim).sum().item()
                total   += b_size
        return correct / max(1, total)

    print(f"\nTraining contrastive learner for {args.epochs} epochs…")
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        learner.train()
        epoch_loss = 0.0
        for batch in loader:
            optimizer.zero_grad()
            loss = learner(batch["anchor"], batch["positive"], batch["negatives"])
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        epoch_loss /= len(loader)

        if epoch % 5 == 0 or epoch == 1:
            acc = completeness_accuracy()
            elapsed = time.time() - t0
            print(f"  Epoch {epoch:3d}/{args.epochs}  "
                  f"loss={epoch_loss:.4f}  pos>neg acc={acc:.3f}  ({elapsed:.1f}s)")
            if args.wandb and WANDB_AVAILABLE:
                wandb.log({
                    "epoch": epoch,
                    "trajectory/loss": epoch_loss,
                    "trajectory/pos_neg_accuracy": acc,
                })

    # ── Validate: cosine similarity of complete North Indian meals ─────
    learner.eval()
    with torch.no_grad():
        import torch.nn.functional as F
        # A "complete" North Indian dinner uses all roles
        all_ids  = list(range(len(dataset.dishes)))
        feast_a  = node_repr[all_ids].mean(dim=0)
        feast_b  = node_repr[[0, 7, 2, 3]].mean(dim=0)  # Biryani+Salan+Naan+GulabJamun
        z_a      = F.normalize(learner.projector(feast_a), dim=-1)
        z_b      = F.normalize(learner.projector(feast_b), dim=-1)
        cosine   = (z_a * z_b).sum().item()
        print(f"\nValidation — cosine similarity (complete North Indian dinners): {cosine:.4f}")
        print("Target: > 0.8")

    # ── Save ───────────────────────────────────────────────────────────
    pathlib.Path("data").mkdir(exist_ok=True)
    torch.save(learner.state_dict(), "data/trajectory_weights.pt")
    print("Trajectory weights saved → data/trajectory_weights.pt")

    if args.wandb and WANDB_AVAILABLE:
        wandb.finish()


if __name__ == "__main__":
    main()
