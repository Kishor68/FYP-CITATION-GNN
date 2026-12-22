
from pathlib import Path
from typing import Dict, Mapping, Union

import torch
from torch import nn


FEATURE_ORDER = (
    "S_WC",   # SPECTER2 weak-citation score
    "S_AMP",  # Citation amplification score
    "S_AG",   # Author-group score
    "S_CC",   # Citation-circle score
)

FUSION_FEATURE_ORDER = (
    "S_WC_norm",
    "S_AMP_norm",
    "S_AG_norm",
    "S_CC_norm",
)

WEIGHT_NAMES = (
    "semantic",
    "amplification",
    "author_group",
    "citation_circle",
)


class GlobalAdaptiveWeightLearner(nn.Module):
    """
    Learns four globally shared adaptive weights.

    The same four weights are used for every citation.
    Softmax ensures that weights are non-negative
    and sum to one.
    """

    def __init__(self):
        super().__init__()

        # Four trainable parameters, initialized equally.
        self.weight_logits = nn.Parameter(
            torch.zeros(len(FEATURE_ORDER))
        )

    def forward(self):
        """Return four normalized global weights."""
        return torch.softmax(self.weight_logits, dim=0)

    def get_weight_dict(self) -> Dict[str, float]:
        """Return weights as Python floats."""
        weights = self().detach().cpu().tolist()

        return {
            name: float(value)
            for name, value in zip(WEIGHT_NAMES, weights)
        }


def load_learned_weights(
    checkpoint_path: Union[str, Path],
    map_location: str = "cpu",
) -> Dict[str, float]:
    """Load and validate previously learned weights."""

    checkpoint = torch.load(
        Path(checkpoint_path),
        map_location=map_location,
        weights_only=True,
    )

    if "weights" in checkpoint:
        weights = checkpoint["weights"]

        if isinstance(weights, Mapping):
            result = {
                name: float(weights[name])
                for name in WEIGHT_NAMES
            }
        else:
            values = [float(v) for v in weights]

            if len(values) != 4:
                raise ValueError(
                    "Checkpoint must contain exactly four weights."
                )

            result = dict(zip(WEIGHT_NAMES, values))

    else:
        model = GlobalAdaptiveWeightLearner()
        model.load_state_dict(checkpoint["model_state_dict"])
        result = model.get_weight_dict()

    if any(v < 0 or v > 1 for v in result.values()):
        raise ValueError("Weights must be between 0 and 1.")

    if abs(sum(result.values()) - 1.0) > 1e-5:
        raise ValueError("Weights must sum to 1.")

    return result
