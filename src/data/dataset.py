from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class Dish:
    dish_id: int
    name: str
    cuisine: str
    role: str           # main, side, bread, dessert, beverage, starter
    flavor: list[float] # FlavorDB-style compound overlap vector


class MockMealDataset:
    """
    Mock dataset using the 7 edge relation types from the design doc:
    completes, pairs_with, contrasts_with, substitutes_for,
    precedes, shares_compound, culturally_cooccurs.
    """

    # Must match MealKnowledgeGraph.RELATION_NAMES order
    relation_map = {
        "completes":          0,
        "pairs_with":         1,
        "contrasts_with":     2,
        "substitutes_for":    3,
        "precedes":           4,
        "shares_compound":    5,
        "culturally_cooccurs":6,
    }

    def __init__(self) -> None:
        self.dishes = [
            Dish(0, "Biryani",      "North Indian", "main",     [0.80, 0.20, 0.60, 0.30]),
            Dish(1, "Raita",        "North Indian", "side",     [0.20, 0.80, 0.10, 0.10]),
            Dish(2, "Garlic Naan",  "North Indian", "bread",    [0.50, 0.30, 0.20, 0.20]),
            Dish(3, "Gulab Jamun",  "North Indian", "dessert",  [0.10, 0.90, 0.10, 0.70]),
            Dish(4, "Lassi",        "North Indian", "beverage", [0.20, 0.70, 0.10, 0.40]),
            Dish(5, "Paneer Tikka", "North Indian", "starter",  [0.70, 0.30, 0.40, 0.20]),
            Dish(6, "Dal Makhani",  "North Indian", "main_side",[0.70, 0.40, 0.30, 0.20]),
            Dish(7, "Salan",        "North Indian", "side",     [0.65, 0.25, 0.50, 0.15]),
            Dish(8, "Kheer",        "North Indian", "dessert",  [0.10, 0.85, 0.05, 0.65]),
            Dish(9, "Jalebi",       "North Indian", "dessert",  [0.15, 0.88, 0.08, 0.60]),
        ]
        # Edges aligned with doc's culinary relationships
        self.edges = [
            # (src, dst, rel)
            (0, 7, "completes"),           # Biryani → Salan
            (0, 1, "completes"),           # Biryani → Raita
            (0, 2, "completes"),           # Biryani → Garlic Naan
            (0, 3, "pairs_with"),          # Biryani → Gulab Jamun
            (0, 4, "pairs_with"),          # Biryani → Lassi
            (0, 5, "precedes"),            # Paneer Tikka precedes Biryani (course order)
            (0, 6, "culturally_cooccurs"), # Biryani ↔ Dal Makhani
            (3, 1, "contrasts_with"),      # Gulab Jamun contrasts Raita (sweet vs sour)
            (1, 7, "substitutes_for"),     # Raita substitutes for Salan
            (3, 8, "substitutes_for"),     # Gulab Jamun substitutes for Kheer
            (0, 3, "shares_compound"),     # Biryani and Gulab Jamun share cardamom notes
            (5, 2, "culturally_cooccurs"), # Paneer Tikka ↔ Naan
            (6, 4, "pairs_with"),          # Dal Makhani → Lassi
        ]
        self.name_to_id = {d.name.lower(): d.dish_id for d in self.dishes}

    def to_graph_tensors(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        node_ids = torch.arange(len(self.dishes), dtype=torch.long)
        edge_index = torch.tensor(
            [[s for s, _, _ in self.edges], [d for _, d, _ in self.edges]],
            dtype=torch.long,
        )
        edge_type = torch.tensor(
            [self.relation_map[r] for _, _, r in self.edges], dtype=torch.long
        )
        return node_ids, edge_index, edge_type

    def flavor_tensor(self) -> torch.Tensor:
        return torch.tensor([d.flavor for d in self.dishes], dtype=torch.float32)

    def ids_from_names(self, names: list[str]) -> list[int]:
        return [
            self.name_to_id[n.strip().lower()]
            for n in names
            if n.strip().lower() in self.name_to_id
        ]

    def candidate_ids(self, cart_ids: list[int]) -> list[int]:
        blocked = set(cart_ids)
        return [d.dish_id for d in self.dishes if d.dish_id not in blocked]

    def dish_name(self, dish_id: int) -> str:
        return self.dishes[dish_id].name

    def dish_role(self, dish_id: int) -> str:
        return self.dishes[dish_id].role
