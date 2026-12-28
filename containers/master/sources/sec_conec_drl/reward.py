"""Shared reward construction for real and digital-twin trajectories.

Two shaping modes, and the difference is the paper's point.

``penalty`` (shipped default)
    The shaping terms are priced inside the reward alongside the physical
    terms. Because ``load_imbalance`` is a coefficient of variation while the
    timing terms are ``log1p``-compressed, a re-placement moves the reward far
    more through the shaping term than through response time, and the learner is
    asked to optimize something that is not the operator's objective.

``constraint``
    The shaping terms leave the reward entirely; they are enforced as a bound on
    the action set instead (see ``features.py``). The returned reward is then the
    physical objective by construction, so a policy that improves it cannot be
    improving a proxy.
"""

from __future__ import annotations

import math
from typing import Any

from .config import OnlineDRLConfig


def calculate_reward(config: OnlineDRLConfig, metrics: dict[str, Any]) -> float:
    scale = config.reward_time_scale_ms
    response_cost = math.log1p(float(metrics["response_time_ms"]) / scale)
    processing_cost = math.log1p(
        float(metrics["processing_time_ms"]) / scale
    )
    network_cost = math.log1p(float(metrics["network_wait_ms"]) / scale)
    cost = (
        config.reward_response_weight * response_cost
        + config.reward_processing_weight * processing_cost
        + config.reward_network_weight * network_cost
    )
    if config.reward_shaping_mode == "penalty":
        cost += config.reward_imbalance_weight * float(metrics["load_imbalance"])
        cost += config.reward_overload_weight * float(metrics["overload_ratio"])
    reward = config.reward_success_bonus - cost
    if not metrics.get("success", False):
        reward -= config.reward_failure_penalty
    return max(-config.reward_clip, min(config.reward_clip, reward))
