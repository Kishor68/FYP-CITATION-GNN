import torch
import tempfile
from pathlib import Path

from src.phase2.adaptive_weight_learning import (
    FEATURE_ORDER,
    GlobalAdaptiveWeightLearner,
    WEIGHT_NAMES,
    load_learned_weights,
)


def test_feature_and_weight_order():
    assert FEATURE_ORDER == ("S_WC", "S_AMP", "S_AG", "S_CC")
    assert WEIGHT_NAMES == (
        "semantic",
        "amplification",
        "author_group",
        "citation_circle",
    )


def test_global_weights_are_four_and_sum_to_one():
    model = GlobalAdaptiveWeightLearner()
    weights = model()
    assert weights.shape == (4,)
    assert torch.all(weights >= 0)
    assert torch.all(weights <= 1)
    assert torch.isclose(weights.sum(), torch.tensor(1.0))
    assert torch.allclose(weights, torch.full((4,), 0.25))


def test_global_weights_are_trainable():
    model = GlobalAdaptiveWeightLearner()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    inputs = torch.tensor([[0.9, 0.1, 0.2, 0.0], [0.1, 0.8, 0.1, 0.1]])
    labels = torch.tensor([1.0, 0.0])

    before = model().detach().clone()
    optimizer.zero_grad()
    weights = model()
    scores = (inputs * weights.unsqueeze(0)).sum(dim=1)
    loss = torch.nn.functional.mse_loss(scores, labels)
    loss.backward()
    optimizer.step()
    after = model().detach()

    assert not torch.allclose(before, after)
    assert len(model.get_weight_dict()) == len(WEIGHT_NAMES)
    assert abs(sum(model.get_weight_dict().values()) - 1.0) < 1e-6


def test_load_learned_weights_checkpoint():
    expected = {
        "semantic": 0.5339,
        "amplification": 0.0881,
        "author_group": 0.0995,
        "citation_circle": 0.2785,
    }
    with tempfile.TemporaryDirectory() as tmpdir:
        checkpoint_path = Path(tmpdir) / "adaptive_weights.pt"
        torch.save({"weights": expected}, checkpoint_path)
        loaded = load_learned_weights(checkpoint_path)

    assert loaded == expected
