"""Serializable data structures used by online DRL scheduling."""

from __future__ import annotations

from dataclasses import dataclass, field
from time import time
from typing import Any


@dataclass(slots=True)
class Observation:
    actor_features: list[list[float]]
    task_features: list[float]
    global_features: list[float]
    action_mask: list[bool]
    heuristic_logits: list[float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "actor_features": self.actor_features,
            "task_features": self.task_features,
            "global_features": self.global_features,
            "action_mask": self.action_mask,
            "heuristic_logits": self.heuristic_logits,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Observation":
        return cls(
            actor_features=data["actor_features"],
            task_features=data["task_features"],
            global_features=data["global_features"],
            action_mask=data["action_mask"],
            heuristic_logits=data["heuristic_logits"],
        )


@dataclass(slots=True)
class PolicyStep:
    task_name: str
    original_task_index: int
    observation: Observation
    action: int
    behavior_log_prob: float
    behavior_value: float
    policy_version: int
    heuristic_weight: float


@dataclass(slots=True)
class PlacementEpisode:
    episode_id: str
    user_id: str
    application_name: str
    algorithm: str
    steps: list[PolicyStep]
    actor_host_ids: list[str]
    assignments: list[int]
    task_dependencies: dict[str, list[str]]
    task_order: list[str]
    # Disclosure for the repaired objective: how many (task, Actor) pairs the
    # shaping bound masked, and at how many placement steps it masked every
    # Actor it was consulted for and therefore had to yield.
    constraint_blocks: int = 0
    constraint_yield_steps: int = 0
    created_at_ms: float = field(default_factory=lambda: time() * 1000)
    request_results: list[dict[str, Any]] = field(default_factory=list)
    finalized: bool = False
    feedback_updates: int = 0
    twin_scenario: Any | None = None


@dataclass(slots=True)
class CompletedTrajectory:
    episode_id: str
    user_id: str
    application_name: str
    algorithm: str
    steps: list[PolicyStep]
    reward: float
    metrics: dict[str, Any]
    completed_at_ms: float = field(default_factory=lambda: time() * 1000)
    source: str = "real"
    sample_weight: float = 1.0
    twin_model_version: int | None = None
    model_uncertainty: float = 0.0
    generated_from_episode_id: str | None = None


@dataclass(slots=True)
class ActionOutput:
    action: int
    log_prob: float
    value: float
    policy_version: int
