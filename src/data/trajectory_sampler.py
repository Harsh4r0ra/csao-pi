from __future__ import annotations

import random

import torch
from torch.utils.data import Dataset

from src.data.dataset import MockMealDataset


class MealTrajectoryDataset(Dataset):
    """
    PyTorch Dataset of meal completion trajectories.

    Each sample is a (anchor, positive, negatives) triplet:
    - anchor:   embedding of a partial cart state at step t
    - positive: embedding of the same cart at step t+1 (complete)
    - negatives: embeddings of random incomplete or mismatched carts

    Trajectories are sourced either from Recipe1M+ parsed trajectories
    or from the MockMealDataset graph edges.
    """

    def __init__(
        self,
        trajectories: list[list[str]],
        node_repr: torch.Tensor,
        dish_name_to_id: dict[str, int],
        num_negatives: int = 4,
        seed: int = 42,
    ) -> None:
        self.rng = random.Random(seed)
        self.num_negatives = num_negatives
        self.node_repr = node_repr
        self.name_to_id = dish_name_to_id
        self.num_nodes = node_repr.size(0)

        # Build (partial_ids, full_ids) pairs from trajectories
        self.samples: list[tuple[list[int], list[int]]] = []
        for traj in trajectories:
            ids = [self.name_to_id[n] for n in traj if n in self.name_to_id]
            if len(ids) < 2:
                continue
            for split in range(1, len(ids)):
                partial = ids[:split]
                full    = ids[:split + 1]
                self.samples.append((partial, full))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        partial_ids, full_ids = self.samples[idx]

        anchor   = self.node_repr[partial_ids].mean(dim=0)
        positive = self.node_repr[full_ids].mean(dim=0)

        # Sample negative: a random incomplete partial state
        neg_embeds = []
        all_ids = list(range(self.num_nodes))
        for _ in range(self.num_negatives):
            n = self.rng.randint(1, min(3, self.num_nodes))
            neg_ids = self.rng.sample(all_ids, n)
            neg_embeds.append(self.node_repr[neg_ids].mean(dim=0))

        negatives = torch.stack(neg_embeds, dim=0)  # [num_neg, D]
        return {"anchor": anchor, "positive": positive, "negatives": negatives}


class BehaviorCloningDataset(Dataset):
    """
    Dataset for behavior-cloning the NAR.

    Each sample is (cart_embedding, candidate_embeddings, target_local_idx):
    - cart_embedding:       mean of node_repr for items currently in cart
    - candidate_embeddings: node_repr for all items NOT in cart
    - target_local_idx:     index of the dish added at the next step
    """

    def __init__(
        self,
        trajectories: list[list[str]],
        node_repr: torch.Tensor,
        dish_name_to_id: dict[str, int],
    ) -> None:
        self.node_repr = node_repr
        self.name_to_id = dish_name_to_id
        self.num_nodes = node_repr.size(0)

        self.samples: list[tuple[list[int], int]] = []  # (cart_ids, next_dish_id)
        for traj in trajectories:
            ids = [self.name_to_id[n] for n in traj if n in self.name_to_id]
            if len(ids) < 2:
                continue
            for t in range(len(ids) - 1):
                cart_ids = ids[: t + 1]
                next_id  = ids[t + 1]
                if next_id not in set(cart_ids):
                    self.samples.append((cart_ids, next_id))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        cart_ids, next_id = self.samples[idx]
        blocked      = set(cart_ids)
        candidate_ids = [i for i in range(self.num_nodes) if i not in blocked]

        cart_emb   = self.node_repr[cart_ids].mean(dim=0)
        cand_emb   = self.node_repr[candidate_ids]
        target_idx = candidate_ids.index(next_id)  # local index into candidates

        return {
            "cart_emb":    cart_emb,
            "cand_emb":    cand_emb,
            "target_idx":  torch.tensor(target_idx, dtype=torch.long),
            "candidate_ids": torch.tensor(candidate_ids, dtype=torch.long),
        }


def build_trajectory_dataset_from_mock(
    node_repr: torch.Tensor,
    num_negatives: int = 4,
) -> MealTrajectoryDataset:
    from src.data.parsers import Recipe1MParser
    from src.config import CONFIG

    parser = Recipe1MParser(CONFIG.data.recipe1m_path)
    trajectories = parser.load_trajectories()
    mock = MockMealDataset()
    name_to_id = {d.name.lower(): d.dish_id for d in mock.dishes}
    return MealTrajectoryDataset(trajectories, node_repr, name_to_id, num_negatives)


def build_bc_dataset_from_mock(node_repr: torch.Tensor) -> BehaviorCloningDataset:
    from src.data.parsers import Recipe1MParser
    from src.config import CONFIG

    parser = Recipe1MParser(CONFIG.data.recipe1m_path)
    trajectories = parser.load_trajectories()
    mock = MockMealDataset()
    name_to_id = {d.name.lower(): d.dish_id for d in mock.dishes}
    return BehaviorCloningDataset(trajectories, node_repr, name_to_id)
