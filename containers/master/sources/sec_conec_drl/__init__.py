"""Native real-system online DRL scheduling for FogBus6."""

from __future__ import annotations

from typing import Any

from .config import OnlineDRLConfig
from .metadata import ppo_architecture_and_hyperparameters

DRL_METADATA_KEY = "_sec_conec_drl"

__all__ = [
    "DRL_METADATA_KEY",
    "OnlineDRLConfig",
    "OnlineFeedbackManager",
    "OnlineLearningRuntime",
    "ppo_architecture_and_hyperparameters",
]


def __getattr__(name: str) -> Any:
    if name == "OnlineFeedbackManager":
        from .feedback import OnlineFeedbackManager

        return OnlineFeedbackManager
    if name == "OnlineLearningRuntime":
        from .runtime import OnlineLearningRuntime

        return OnlineLearningRuntime
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
