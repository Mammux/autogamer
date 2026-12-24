"""Small no-search self-play learner."""

from .features import CONTEXT_DIM, batch_features, feature_shapes, rule_context_features
from .model import PolicyValueNet, default_model_config
from .train import TrainingConfig, TrainingResult, train

__all__ = [
    "PolicyValueNet",
    "TrainingConfig",
    "TrainingResult",
    "CONTEXT_DIM",
    "batch_features",
    "default_model_config",
    "feature_shapes",
    "rule_context_features",
    "train",
]
