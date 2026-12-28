"""Online learning algorithms used by the SecConEC DRL scheduler.

These implementations consume trajectories produced by real SecConEC
application placements. They are deliberately framework-native: no Gym or
external RL library is required.
"""

from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from torch.distributions import Categorical

from .config import OnlineDRLConfig
from .models import ActorCriticNetwork, QNetwork, observation_tensors
from .types import ActionOutput, CompletedTrajectory, Observation, PolicyStep


@dataclass(slots=True)
class ReplayTransition:
    observation: Observation
    action: int
    reward: float
    next_observation: Observation | None
    done: bool
    sample_weight: float = 1.0


def _normalise_advantages(values: list[float]) -> list[float]:
    """Centre and scale advantages by their batch mean and standard deviation.

    This is PPO's shipped transform (``(a - mean) / (std + 1e-8)`` with the
    population standard deviation), factored out so the optional
    ``advantage_normalization`` setting applies the identical transform to
    every algorithm instead of only the one that historically hard-coded it.
    """
    if len(values) <= 1:
        return [float(value) for value in values]
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    std = math.sqrt(max(0.0, variance))
    return [(value - mean) / (std + 1e-8) for value in values]


def _combined_policy(
    model: ActorCriticNetwork,
    observation: Observation,
    device: torch.device,
    heuristic_weight: float,
    temperature: float,
) -> tuple[Categorical, torch.Tensor]:
    logits, value = model(observation, device)
    _, _, _, _, heuristic = observation_tensors(observation, device)
    combined = (logits + heuristic_weight * heuristic) / temperature
    return Categorical(logits=combined), value


class OnlineAlgorithm:
    """Common online algorithm interface."""

    def __init__(self, config: OnlineDRLConfig):
        self.config = config
        self.device = torch.device(config.device)

    def act(
        self,
        observation: Observation,
        heuristic_weight: float,
        policy_version: int,
        completed_episodes: int,
        deterministic: bool,
    ) -> ActionOutput:
        raise NotImplementedError

    def update(
        self,
        trajectories: list[CompletedTrajectory],
        current_policy_version: int,
    ) -> dict[str, float]:
        raise NotImplementedError

    def model_state_dict(self) -> dict[str, Any]:
        raise NotImplementedError

    def load_model_state_dict(self, state: dict[str, Any]) -> None:
        raise NotImplementedError

    def checkpoint_state(self) -> dict[str, Any]:
        raise NotImplementedError

    def load_checkpoint_state(self, state: dict[str, Any]) -> None:
        raise NotImplementedError


class ActorCriticAlgorithm(OnlineAlgorithm):
    """Shared functionality for PPO/A2C/A3C/APPO/IMPALA."""

    def __init__(self, config: OnlineDRLConfig):
        super().__init__(config)
        self.model = ActorCriticNetwork(config.hidden_dim).to(self.device)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=config.learning_rate
        )

    def act(
        self,
        observation: Observation,
        heuristic_weight: float,
        policy_version: int,
        completed_episodes: int,
        deterministic: bool,
    ) -> ActionOutput:
        del completed_episodes
        self.model.eval()
        with torch.no_grad():
            distribution, value = _combined_policy(
                self.model,
                observation,
                self.device,
                heuristic_weight,
                self.config.action_temperature,
            )
            if deterministic:
                action = int(torch.argmax(distribution.logits).item())
            else:
                action = int(distribution.sample().item())
            log_prob = float(
                distribution.log_prob(
                    torch.tensor(action, device=self.device)
                ).item()
            )
        return ActionOutput(
            action=action,
            log_prob=log_prob,
            value=float(value.item()),
            policy_version=policy_version,
        )

    def _evaluate_step(
        self, step: PolicyStep
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        distribution, value = _combined_policy(
            self.model,
            step.observation,
            self.device,
            step.heuristic_weight,
            self.config.action_temperature,
        )
        action = torch.tensor(step.action, device=self.device)
        return distribution.log_prob(action), value, distribution.entropy()

    def _returns_and_advantages(
        self, trajectory: CompletedTrajectory
    ) -> tuple[list[float], list[float]]:
        steps = trajectory.steps
        values = [step.behavior_value for step in steps]
        rewards = [0.0 for _ in steps]
        rewards[-1] = trajectory.reward
        advantages = [0.0 for _ in steps]
        returns = [0.0 for _ in steps]
        gae = 0.0
        next_value = 0.0
        for index in range(len(steps) - 1, -1, -1):
            delta = (
                rewards[index]
                + self.config.gamma * next_value
                - values[index]
            )
            gae = delta + self.config.gamma * self.config.gae_lambda * gae
            advantages[index] = gae
            returns[index] = gae + values[index]
            next_value = values[index]
        return returns, advantages

    def _actor_critic_samples(
        self, trajectories: list[CompletedTrajectory]
    ) -> list[tuple[PolicyStep, float, float, float]]:
        """Batch samples ``(step, target_return, advantage, weight)``.

        Advantages are normalised only when ``advantage_normalization`` says
        this algorithm should (see ``OnlineDRLConfig.normalizes_advantages``),
        which is ``auto``-off for A2C/A3C and therefore exactly their shipped
        behaviour by default.
        """
        samples: list[tuple[PolicyStep, float, float, float]] = []
        for trajectory in trajectories:
            trajectory_weight = max(0.0, float(trajectory.sample_weight))
            returns, advantages = self._returns_and_advantages(trajectory)
            samples.extend(
                (step, target_return, advantage, trajectory_weight)
                for step, target_return, advantage in zip(
                    trajectory.steps, returns, advantages
                )
            )
        if self.config.normalizes_advantages() and samples:
            normalised = _normalise_advantages(
                [sample[2] for sample in samples]
            )
            samples = [
                (sample[0], sample[1], normalised[index], sample[3])
                for index, sample in enumerate(samples)
            ]
        return samples

    def _step_optimizer(self, loss: torch.Tensor) -> float:
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient_norm = nn.utils.clip_grad_norm_(
            self.model.parameters(), self.config.max_grad_norm
        )
        self.optimizer.step()
        return float(gradient_norm.item())

    def model_state_dict(self) -> dict[str, Any]:
        return self.model.state_dict()

    def load_model_state_dict(self, state: dict[str, Any]) -> None:
        self.model.load_state_dict(state)

    def checkpoint_state(self) -> dict[str, Any]:
        return {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
        }

    def load_checkpoint_state(self, state: dict[str, Any]) -> None:
        self.model.load_state_dict(state["model"])
        if "optimizer" in state:
            self.optimizer.load_state_dict(state["optimizer"])


class PPOAlgorithm(ActorCriticAlgorithm):
    """Online PPO over completed real application trajectories."""

    def update(
        self,
        trajectories: list[CompletedTrajectory],
        current_policy_version: int,
    ) -> dict[str, float]:
        accepted: list[CompletedTrajectory] = []
        dropped_stale_twin = 0
        for trajectory in trajectories:
            if trajectory.source == "twin":
                trajectory_version = max(
                    step.policy_version for step in trajectory.steps
                )
                if (
                    current_policy_version - trajectory_version
                    > self.config.twin_max_policy_lag
                ):
                    dropped_stale_twin += 1
                    continue
            accepted.append(trajectory)
        samples: list[tuple[PolicyStep, float, float, float]] = []
        for trajectory in accepted:
            returns, advantages = self._returns_and_advantages(trajectory)
            weight = max(0.0, float(trajectory.sample_weight))
            samples.extend(
                (step, target_return, advantage, weight)
                for step, target_return, advantage in zip(
                    trajectory.steps, returns, advantages
                )
            )
        if not samples:
            return {"updated": 0.0}
        advantages = [sample[2] for sample in samples]
        if self.config.normalizes_advantages():
            advantages = _normalise_advantages(advantages)
        indexed_samples = [
            (sample[0], sample[1], advantages[index], sample[3])
            for index, sample in enumerate(samples)
        ]

        losses: list[float] = []
        policy_losses: list[float] = []
        value_losses: list[float] = []
        entropies: list[float] = []
        gradient_norm = 0.0
        self.model.train()
        for _ in range(self.config.update_epochs):
            random.shuffle(indexed_samples)
            total_loss = torch.zeros((), device=self.device)
            weight_sum = sum(sample[3] for sample in indexed_samples)
            for step, target_return, advantage, sample_weight in indexed_samples:
                log_prob, value, entropy = self._evaluate_step(step)
                old_log_prob = torch.tensor(
                    step.behavior_log_prob,
                    dtype=torch.float32,
                    device=self.device,
                )
                ratio = torch.exp(log_prob - old_log_prob)
                advantage_value = torch.tensor(
                    advantage, dtype=torch.float32, device=self.device
                )
                unclipped = ratio * advantage_value
                clipped = torch.clamp(
                    ratio,
                    1.0 - self.config.clip_ratio,
                    1.0 + self.config.clip_ratio,
                ) * advantage_value
                policy_loss = -torch.minimum(unclipped, clipped)
                target = torch.tensor(
                    target_return, dtype=torch.float32, device=self.device
                )
                value_loss = torch.square(value - target)
                loss = (
                    policy_loss
                    + self.config.value_coef * value_loss
                    - self.config.entropy_coef * entropy
                )
                total_loss = total_loss + sample_weight * loss
                policy_losses.append(float(policy_loss.detach().item()))
                value_losses.append(float(value_loss.detach().item()))
                entropies.append(float(entropy.detach().item()))
            total_loss = total_loss / max(weight_sum, 1e-8)
            gradient_norm = self._step_optimizer(total_loss)
            losses.append(float(total_loss.detach().item()))
        return {
            "updated": 1.0,
            "loss": sum(losses) / len(losses),
            "policy_loss": sum(policy_losses) / len(policy_losses),
            "value_loss": sum(value_losses) / len(value_losses),
            "entropy": sum(entropies) / len(entropies),
            "gradient_norm": gradient_norm,
            "samples": float(len(samples)),
            "dropped_stale_twin_trajectories": float(dropped_stale_twin),
        }


class APPOAlgorithm(PPOAlgorithm):
    """Asynchronous PPO with stale-policy trajectory filtering."""

    def update(
        self,
        trajectories: list[CompletedTrajectory],
        current_policy_version: int,
    ) -> dict[str, float]:
        accepted = []
        dropped = 0
        for trajectory in trajectories:
            trajectory_version = max(
                step.policy_version for step in trajectory.steps
            )
            policy_lag = current_policy_version - trajectory_version
            if policy_lag > self.config.max_policy_lag:
                dropped += 1
                continue
            accepted.append(trajectory)
        metrics = super().update(accepted, current_policy_version)
        metrics["dropped_stale_trajectories"] = float(dropped)
        return metrics


class A2CAlgorithm(ActorCriticAlgorithm):
    """Synchronous advantage actor-critic on real completed trajectories."""

    def update(
        self,
        trajectories: list[CompletedTrajectory],
        current_policy_version: int,
    ) -> dict[str, float]:
        del current_policy_version
        if not trajectories:
            return {"updated": 0.0}
        self.model.train()
        total_loss = torch.zeros((), device=self.device)
        policy_total = 0.0
        value_total = 0.0
        entropy_total = 0.0
        sample_count = 0
        weight_sum = 0.0
        for step, target_return, advantage, trajectory_weight in (
            self._actor_critic_samples(trajectories)
        ):
            log_prob, value, entropy = self._evaluate_step(step)
            advantage_value = torch.tensor(
                advantage, dtype=torch.float32, device=self.device
            )
            target = torch.tensor(
                target_return, dtype=torch.float32, device=self.device
            )
            policy_loss = -log_prob * advantage_value.detach()
            value_loss = torch.square(value - target)
            loss = (
                policy_loss
                + self.config.value_coef * value_loss
                - self.config.entropy_coef * entropy
            )
            total_loss = total_loss + trajectory_weight * loss
            policy_total += float(policy_loss.detach().item())
            value_total += float(value_loss.detach().item())
            entropy_total += float(entropy.detach().item())
            sample_count += 1
            weight_sum += trajectory_weight
        total_loss = total_loss / max(weight_sum, 1e-8)
        gradient_norm = self._step_optimizer(total_loss)
        return {
            "updated": 1.0,
            "loss": float(total_loss.detach().item()),
            "policy_loss": policy_total / sample_count,
            "value_loss": value_total / sample_count,
            "entropy": entropy_total / sample_count,
            "gradient_norm": gradient_norm,
            "samples": float(sample_count),
        }


class A3CAlgorithm(A2CAlgorithm):
    """A3C worker loss and shared-model gradient application."""

    def compute_gradients(
        self, trajectories: list[CompletedTrajectory]
    ) -> tuple[list[torch.Tensor | None], dict[str, float]]:
        """Compute worker gradients without mutating the shared model."""
        if not trajectories:
            return [], {"updated": 0.0}
        self.model.train()
        total_loss = torch.zeros((), device=self.device)
        policy_total = 0.0
        value_total = 0.0
        entropy_total = 0.0
        sample_count = 0
        weight_sum = 0.0
        for step, target_return, advantage, trajectory_weight in (
            self._actor_critic_samples(trajectories)
        ):
            log_prob, value, entropy = self._evaluate_step(step)
            advantage_value = torch.tensor(
                advantage, dtype=torch.float32, device=self.device
            )
            target = torch.tensor(
                target_return, dtype=torch.float32, device=self.device
            )
            policy_loss = -log_prob * advantage_value.detach()
            value_loss = torch.square(value - target)
            loss = (
                policy_loss
                + self.config.value_coef * value_loss
                - self.config.entropy_coef * entropy
            )
            total_loss = total_loss + trajectory_weight * loss
            policy_total += float(policy_loss.detach().item())
            value_total += float(value_loss.detach().item())
            entropy_total += float(entropy.detach().item())
            sample_count += 1
            weight_sum += trajectory_weight
        total_loss = total_loss / max(weight_sum, 1e-8)
        self.optimizer.zero_grad(set_to_none=True)
        total_loss.backward()
        gradient_norm = nn.utils.clip_grad_norm_(
            self.model.parameters(), self.config.max_grad_norm
        )
        gradients = [
            None if parameter.grad is None
            else parameter.grad.detach().cpu().clone()
            for parameter in self.model.parameters()
        ]
        return gradients, {
            "updated": 1.0,
            "loss": float(total_loss.detach().item()),
            "policy_loss": policy_total / sample_count,
            "value_loss": value_total / sample_count,
            "entropy": entropy_total / sample_count,
            "gradient_norm": float(gradient_norm.item()),
            "samples": float(sample_count),
        }

    def apply_gradients(
        self, gradients: list[torch.Tensor | None]
    ) -> None:
        """Apply one asynchronous worker gradient to the shared model."""
        self.optimizer.zero_grad(set_to_none=True)
        for parameter, gradient in zip(self.model.parameters(), gradients):
            if gradient is not None:
                parameter.grad = gradient.to(self.device)
        self.optimizer.step()


class IMPALAAlgorithm(ActorCriticAlgorithm):
    """IMPALA-style actor-learner update with V-trace correction."""

    def _vtrace_prepass(self, trajectory: CompletedTrajectory) -> dict[str, Any]:
        """V-trace targets and policy advantages as floats, under no_grad.

        The targets and advantages are computed once, from the frozen model,
        so the optional advantage normalisation can use the whole batch's
        statistics and the gradient pass then uses the same numbers.
        """
        behavior_log_probs = [
            torch.tensor(
                step.behavior_log_prob,
                dtype=torch.float32,
                device=self.device,
            )
            for step in trajectory.steps
        ]
        with torch.no_grad():
            current_log_probs = []
            current_values = []
            for step in trajectory.steps:
                log_prob, value, _entropy = self._evaluate_step(step)
                current_log_probs.append(log_prob)
                current_values.append(value)
        rewards = [
            torch.zeros((), device=self.device)
            for _ in trajectory.steps
        ]
        rewards[-1] = torch.tensor(
            trajectory.reward, dtype=torch.float32, device=self.device
        )
        rhos = [
            torch.exp(current - behavior)
            for current, behavior in zip(
                current_log_probs, behavior_log_probs
            )
        ]
        clipped_rhos = [torch.clamp(rho, max=1.0) for rho in rhos]
        cs = [torch.clamp(rho, max=1.0) for rho in rhos]
        values_detached = [value.detach().clone() for value in current_values]
        vtrace_targets = [
            torch.zeros((), device=self.device)
            for _ in trajectory.steps
        ]
        next_vs = torch.zeros((), device=self.device)
        next_value = torch.zeros((), device=self.device)
        for index in range(len(trajectory.steps) - 1, -1, -1):
            delta = clipped_rhos[index] * (
                rewards[index]
                + self.config.gamma * next_value
                - values_detached[index]
            )
            current_vs = (
                values_detached[index]
                + delta
                + self.config.gamma
                * cs[index]
                * (next_vs - next_value)
            )
            vtrace_targets[index] = current_vs
            next_vs = current_vs
            next_value = values_detached[index]
        policy_advantages: list[float] = []
        for index in range(len(trajectory.steps)):
            next_target = (
                vtrace_targets[index + 1]
                if index + 1 < len(vtrace_targets)
                else torch.zeros((), device=self.device)
            )
            advantage = torch.clamp(rhos[index], max=1.0) * (
                rewards[index]
                + self.config.gamma * next_target
                - values_detached[index]
            )
            policy_advantages.append(float(advantage.item()))
        return {
            "vtrace_targets": [float(item.item()) for item in vtrace_targets],
            "policy_advantages": policy_advantages,
        }

    def update(
        self,
        trajectories: list[CompletedTrajectory],
        current_policy_version: int,
    ) -> dict[str, float]:
        del current_policy_version
        if not trajectories:
            return {"updated": 0.0}
        normalise = self.config.normalizes_advantages()
        # V-trace needs the current policy's values and log-probs before the
        # gradient pass. When advantage normalisation is on, the same prepass
        # is what supplies the batch statistics, so it is not extra work for
        # the default ``auto`` (IMPALA does not normalise there).
        with torch.no_grad():
            prepared = [
                self._vtrace_prepass(trajectory) for trajectory in trajectories
            ]
        if normalise:
            flat = [
                advantage
                for item in prepared
                for advantage in item["policy_advantages"]
            ]
            normalised = _normalise_advantages(flat)
            offset = 0
            for item in prepared:
                count = len(item["policy_advantages"])
                item["policy_advantages"] = normalised[offset:offset + count]
                offset += count
        self.model.train()
        total_loss = torch.zeros((), device=self.device)
        policy_total = 0.0
        value_total = 0.0
        entropy_total = 0.0
        sample_count = 0
        weight_sum = 0.0
        for trajectory, item in zip(trajectories, prepared):
            trajectory_weight = max(0.0, float(trajectory.sample_weight))
            vtrace_targets = item["vtrace_targets"]
            policy_advantages = item["policy_advantages"]
            entropies = []
            current_log_probs = []
            current_values = []
            for step in trajectory.steps:
                log_prob, value, entropy = self._evaluate_step(step)
                current_log_probs.append(log_prob)
                current_values.append(value)
                entropies.append(entropy)
            for index, step in enumerate(trajectory.steps):
                del step
                policy_loss = (
                    -current_log_probs[index]
                    * torch.tensor(
                        policy_advantages[index],
                        dtype=torch.float32,
                        device=self.device,
                    )
                )
                value_loss = torch.square(
                    current_values[index]
                    - torch.tensor(
                        vtrace_targets[index],
                        dtype=torch.float32,
                        device=self.device,
                    )
                )
                loss = (
                    policy_loss
                    + self.config.value_coef * value_loss
                    - self.config.entropy_coef * entropies[index]
                )
                total_loss = total_loss + trajectory_weight * loss
                policy_total += float(policy_loss.detach().item())
                value_total += float(value_loss.detach().item())
                entropy_total += float(entropies[index].detach().item())
                sample_count += 1
                weight_sum += trajectory_weight
        total_loss = total_loss / max(weight_sum, 1e-8)
        gradient_norm = self._step_optimizer(total_loss)
        return {
            "updated": 1.0,
            "loss": float(total_loss.detach().item()),
            "policy_loss": policy_total / sample_count,
            "value_loss": value_total / sample_count,
            "entropy": entropy_total / sample_count,
            "gradient_norm": gradient_norm,
            "samples": float(sample_count),
        }


class DQNAlgorithm(OnlineAlgorithm):
    """Online DQN with replay over real placement transitions."""

    def __init__(self, config: OnlineDRLConfig):
        super().__init__(config)
        self.model = QNetwork(config.hidden_dim).to(self.device)
        self.target_model = QNetwork(config.hidden_dim).to(self.device)
        self.target_model.load_state_dict(self.model.state_dict())
        self.target_model.eval()
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=config.learning_rate
        )
        self.replay: deque[ReplayTransition] = deque(
            maxlen=config.replay_capacity
        )
        self.update_count = 0

    def _epsilon(self, completed_episodes: int) -> float:
        decay = max(1, self.config.dqn_epsilon_decay_episodes)
        progress = min(1.0, completed_episodes / decay)
        return (
            self.config.dqn_epsilon_start
            + progress
            * (self.config.dqn_epsilon_end
               - self.config.dqn_epsilon_start)
        )

    def act(
        self,
        observation: Observation,
        heuristic_weight: float,
        policy_version: int,
        completed_episodes: int,
        deterministic: bool,
    ) -> ActionOutput:
        self.model.eval()
        with torch.no_grad():
            q_values = self.model(observation, self.device)
            _, _, _, mask, heuristic = observation_tensors(
                observation, self.device
            )
            scores = q_values + heuristic_weight * heuristic
            valid_actions = torch.nonzero(mask).squeeze(-1).tolist()
            epsilon = 0.0 if deterministic else self._epsilon(
                completed_episodes
            )
            if random.random() < epsilon:
                action = int(random.choice(valid_actions))
            else:
                action = int(torch.argmax(scores).item())
            value = float(q_values[action].item())
        return ActionOutput(
            action=action,
            log_prob=0.0,
            value=value,
            policy_version=policy_version,
        )

    def update(
        self,
        trajectories: list[CompletedTrajectory],
        current_policy_version: int,
    ) -> dict[str, float]:
        del current_policy_version
        for trajectory in trajectories:
            for index, step in enumerate(trajectory.steps):
                done = index == len(trajectory.steps) - 1
                reward = trajectory.reward if done else 0.0
                next_observation = (
                    trajectory.steps[index + 1].observation
                    if not done else None
                )
                self.replay.append(ReplayTransition(
                    observation=step.observation,
                    action=step.action,
                    reward=reward,
                    next_observation=next_observation,
                    done=done,
                    sample_weight=max(0.0, float(trajectory.sample_weight)),
                ))
        minimum = min(4, self.config.replay_batch_size)
        if len(self.replay) < minimum:
            return {
                "updated": 0.0,
                "replay_size": float(len(self.replay)),
            }
        batch_size = min(self.config.replay_batch_size, len(self.replay))
        batch = random.sample(list(self.replay), batch_size)
        self.model.train()
        losses = []
        for transition in batch:
            q_values = self.model(transition.observation, self.device)
            predicted = q_values[transition.action]
            with torch.no_grad():
                target = torch.tensor(
                    transition.reward,
                    dtype=torch.float32,
                    device=self.device,
                )
                if not transition.done and transition.next_observation:
                    next_q = self.target_model(
                        transition.next_observation, self.device
                    ).max()
                    target = target + self.config.gamma * next_q
            losses.append(
                transition.sample_weight
                * nn.functional.smooth_l1_loss(predicted, target)
            )
        denominator = max(
            sum(item.sample_weight for item in batch), 1e-8
        )
        loss = torch.stack(losses).sum() / denominator
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient_norm = nn.utils.clip_grad_norm_(
            self.model.parameters(), self.config.max_grad_norm
        )
        self.optimizer.step()
        self.update_count += 1
        if self.update_count % self.config.dqn_target_sync_updates == 0:
            self.target_model.load_state_dict(self.model.state_dict())
        return {
            "updated": 1.0,
            "loss": float(loss.detach().item()),
            "gradient_norm": float(gradient_norm.item()),
            "samples": float(batch_size),
            "replay_size": float(len(self.replay)),
        }

    def model_state_dict(self) -> dict[str, Any]:
        return self.model.state_dict()

    def load_model_state_dict(self, state: dict[str, Any]) -> None:
        self.model.load_state_dict(state)
        self.target_model.load_state_dict(state)

    def checkpoint_state(self) -> dict[str, Any]:
        return {
            "model": self.model.state_dict(),
            "target_model": self.target_model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "update_count": self.update_count,
        }

    def load_checkpoint_state(self, state: dict[str, Any]) -> None:
        self.model.load_state_dict(state["model"])
        self.target_model.load_state_dict(
            state.get("target_model", state["model"])
        )
        if "optimizer" in state:
            self.optimizer.load_state_dict(state["optimizer"])
        self.update_count = int(state.get("update_count", 0))


def create_algorithm(config: OnlineDRLConfig) -> OnlineAlgorithm:
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    name = config.algorithm.upper()
    if name == "PPO":
        return PPOAlgorithm(config)
    if name == "A2C":
        return A2CAlgorithm(config)
    if name == "A3C":
        return A3CAlgorithm(config)
    if name == "IMPALA":
        return IMPALAAlgorithm(config)
    if name == "APPO":
        return APPOAlgorithm(config)
    if name == "DQN":
        return DQNAlgorithm(config)
    raise ValueError(f"Unsupported algorithm: {name}")
