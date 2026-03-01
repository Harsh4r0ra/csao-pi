from __future__ import annotations

import json
import random
from pathlib import Path

import torch

from src.data.dataset import Dish, MockMealDataset


# ---------------------------------------------------------------------------
# FlavorDB Parser
# ---------------------------------------------------------------------------

class FlavorDBParser:
    """
    Parses the FlavorDB dataset (entity_alias_FlavoDb.json) to produce
    dish → flavor-compound overlap vectors.

    If the data file is absent, falls back to synthetic random vectors
    so the rest of the pipeline remains fully runnable.
    """

    def __init__(self, data_path: Path, flavor_dim: int = 32) -> None:
        self.data_path = Path(data_path)
        self.flavor_dim = flavor_dim

    def load(self) -> dict[str, list[float]]:
        """Returns {dish_name: [compound_overlap_vector]}."""
        if not self.data_path.exists():
            print(f"[FlavorDBParser] {self.data_path} not found — using synthetic flavor vectors.")
            return self._synthetic()

        try:
            raw = json.loads(self.data_path.read_text(encoding="utf-8"))
            dish_vectors: dict[str, list[float]] = {}
            all_compounds: list[str] = []

            for entry in raw:
                compounds = entry.get("compounds", [])
                all_compounds.extend(compounds)
            all_compounds = sorted(set(all_compounds))
            comp_idx = {c: i for i, c in enumerate(all_compounds)}
            dim = min(len(all_compounds), self.flavor_dim)

            for entry in raw:
                name = entry.get("entity_alias_readable", "")
                compounds = entry.get("compounds", [])
                vec = [0.0] * dim
                for c in compounds:
                    idx = comp_idx.get(c, -1)
                    if 0 <= idx < dim:
                        vec[idx] = 1.0
                dish_vectors[name.lower()] = vec

            print(f"[FlavorDBParser] Loaded {len(dish_vectors)} dishes, {dim} compounds.")
            return dish_vectors
        except Exception as exc:
            print(f"[FlavorDBParser] Parse error ({exc}) — using synthetic flavor vectors.")
            return self._synthetic()

    def _synthetic(self) -> dict[str, list[float]]:
        """Generate reproducible random flavor vectors from mock dataset dish names."""
        mock = MockMealDataset()
        rng = random.Random(42)
        return {
            d.name.lower(): [round(rng.uniform(0, 1), 3) for _ in range(self.flavor_dim)]
            for d in mock.dishes
        }


# ---------------------------------------------------------------------------
# Recipe1M+ Parser
# ---------------------------------------------------------------------------

class Recipe1MParser:
    """
    Parses Recipe1M+ (layer1.json) to extract meal trajectories:
    sequences of ingredient/dish additions that constitute a complete recipe.

    If the data file is absent, generates synthetic trajectories from the
    mock dataset graph edges so the training pipeline can still execute.
    """

    def __init__(self, data_path: Path, max_recipes: int = 50_000) -> None:
        self.data_path = Path(data_path)
        self.max_recipes = max_recipes

    def load_trajectories(self) -> list[list[str]]:
        """
        Returns a list of meal trajectories.
        Each trajectory is an ordered list of dish/ingredient names
        representing the construction sequence.
        """
        if not self.data_path.exists():
            print(f"[Recipe1MParser] {self.data_path} not found — using synthetic trajectories.")
            return self._synthetic_trajectories()

        try:
            raw = json.loads(self.data_path.read_text(encoding="utf-8"))
            trajectories: list[list[str]] = []
            for recipe in raw[: self.max_recipes]:
                ingredients = [
                    ing["text"].lower()
                    for ing in recipe.get("ingredients", [])
                    if ing.get("text")
                ]
                if len(ingredients) >= 2:
                    trajectories.append(ingredients)
            print(f"[Recipe1MParser] Loaded {len(trajectories)} trajectories.")
            return trajectories
        except Exception as exc:
            print(f"[Recipe1MParser] Parse error ({exc}) — using synthetic trajectories.")
            return self._synthetic_trajectories()

    def _synthetic_trajectories(self) -> list[list[str]]:
        """
        Build synthetic trajectories from MockMealDataset edges:
        For each 'completes' or 'pairs_with' edge we emit a partial → full trajectory.
        """
        mock = MockMealDataset()
        name_map = {d.dish_id: d.name.lower() for d in mock.dishes}

        # Group `completes` targets per source dish
        completions: dict[int, list[int]] = {}
        for src, dst, rel in mock.edges:
            if rel in ("completes", "pairs_with", "precedes"):
                completions.setdefault(src, []).append(dst)

        trajectories: list[list[str]] = []
        for src, targets in completions.items():
            base = [name_map[src]]
            for i in range(1, len(targets) + 1):
                traj = base + [name_map[t] for t in targets[:i]]
                trajectories.append(traj)

        # Duplicate to get a non-trivial training set size (small for mock mode)
        trajectories = trajectories * 10
        random.Random(42).shuffle(trajectories)
        print(f"[Recipe1MParser] Generated {len(trajectories)} synthetic trajectories.")
        return trajectories
