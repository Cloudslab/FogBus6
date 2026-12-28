"""Variable-actor neural networks for online scheduling."""

from __future__ import annotations

import torch
from torch import nn

from .features import ACTOR_FEATURE_DIM, GLOBAL_FEATURE_DIM, TASK_FEATURE_DIM
from .types import Observation


def observation_tensors(observation: Observation, device: torch.device):
    actor = torch.tensor(
        observation.actor_features, dtype=torch.float32, device=device
    )
    task = torch.tensor(
        observation.task_features, dtype=torch.float32, device=device
    )
    global_features = torch.tensor(
        observation.global_features, dtype=torch.float32, device=device
    )
    mask = torch.tensor(
        observation.action_mask, dtype=torch.bool, device=device
    )
    heuristic = torch.tensor(
        observation.heuristic_logits, dtype=torch.float32, device=device
    )
    return actor, task, global_features, mask, heuristic


class ActorCriticNetwork(nn.Module):
    """Shared actor scorer supporting a variable number of SecConEC Actors."""

    def __init__(self, hidden_dim: int = 128):
        super().__init__()
        self.actor_encoder = nn.Sequential(
            nn.Linear(ACTOR_FEATURE_DIM, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.task_encoder = nn.Sequential(
            nn.Linear(TASK_FEATURE_DIM, hidden_dim), nn.Tanh()
        )
        self.global_encoder = nn.Sequential(
            nn.Linear(GLOBAL_FEATURE_DIM, hidden_dim), nn.Tanh()
        )
        self.policy_head = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        self.value_head = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, observation: Observation,
                device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        actor, task, global_features, mask, _ = observation_tensors(
            observation, device
        )
        actor_embedding = self.actor_encoder(actor)
        task_embedding = self.task_encoder(task)
        global_embedding = self.global_encoder(global_features)
        repeated_task = task_embedding.unsqueeze(0).expand(
            actor_embedding.shape[0], -1
        )
        repeated_global = global_embedding.unsqueeze(0).expand(
            actor_embedding.shape[0], -1
        )
        logits = self.policy_head(torch.cat(
            [actor_embedding, repeated_task, repeated_global], dim=-1
        )).squeeze(-1)
        logits = logits.masked_fill(~mask, -1e9)
        pooled_actor = actor_embedding.mean(dim=0)
        value = self.value_head(torch.cat(
            [pooled_actor, task_embedding, global_embedding], dim=-1
        )).squeeze(-1)
        return logits, value


class QNetwork(nn.Module):
    """Per-Actor Q scorer supporting variable action counts."""

    def __init__(self, hidden_dim: int = 128):
        super().__init__()
        self.actor_encoder = nn.Sequential(
            nn.Linear(ACTOR_FEATURE_DIM, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
        )
        self.task_encoder = nn.Sequential(
            nn.Linear(TASK_FEATURE_DIM, hidden_dim), nn.ReLU()
        )
        self.global_encoder = nn.Sequential(
            nn.Linear(GLOBAL_FEATURE_DIM, hidden_dim), nn.ReLU()
        )
        self.q_head = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, observation: Observation,
                device: torch.device) -> torch.Tensor:
        actor, task, global_features, mask, _ = observation_tensors(
            observation, device
        )
        actor_embedding = self.actor_encoder(actor)
        task_embedding = self.task_encoder(task).unsqueeze(0).expand(
            actor_embedding.shape[0], -1
        )
        global_embedding = self.global_encoder(global_features).unsqueeze(0)
        global_embedding = global_embedding.expand(actor_embedding.shape[0], -1)
        q_values = self.q_head(torch.cat(
            [actor_embedding, task_embedding, global_embedding], dim=-1
        )).squeeze(-1)
        return q_values.masked_fill(~mask, -1e9)
