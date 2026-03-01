import torch

from src.models.trajectory import MealTrajectoryContrastiveLearner


def test_infonce_finite() -> None:
    torch.manual_seed(0)
    learner = MealTrajectoryContrastiveLearner(embedding_dim=16, projection_dim=8, temperature=0.2)
    anchor = torch.randn(4, 16)
    positive = anchor + 0.01 * torch.randn(4, 16)
    negatives = torch.randn(8, 16)

    loss = learner(anchor, positive, negatives)
    assert torch.isfinite(loss)
    assert loss.item() > 0


def test_completeness_mask() -> None:
    probs = torch.tensor([[0.2, 0.7], [0.4, 0.5], [0.8, 0.1]])
    mask = MealTrajectoryContrastiveLearner.completeness_positive_mask(probs, threshold=0.6)
    assert mask.tolist() == [True, False, True]
