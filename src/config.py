from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class ModelConfig:
    hidden_dim: int = 128
    num_relations: int = 7       # matches MealKnowledgeGraph.RELATION_NAMES
    num_schemas: int = 50        # learnable meal-type schemas (as per design doc)
    num_gaps: int = 8            # gap categories (bread, side, dessert, drink, etc.)
    context_dim: int = 4         # [acceptance, aov_lift, diversity, latency]
    nhead: int = 4               # Transformer attention heads
    dropout: float = 0.1


@dataclass(frozen=True)
class DataConfig:
    use_mock_data: bool = True
    recipe1m_path: Path = Path("data/recipe1m")
    flavordb_path: Path = Path("data/flavordb")


@dataclass(frozen=True)
class AppConfig:
    seed: int = 42
    top_k_default: int = 5
    inference_target_ms: int = 200
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)


CONFIG = AppConfig()
