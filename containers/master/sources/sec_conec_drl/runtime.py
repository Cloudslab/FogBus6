"""Threaded online actor-learner runtime for real and Twin trajectories."""

from __future__ import annotations

import json
import os
from copy import deepcopy
from pathlib import Path
from queue import Empty, Queue
from threading import Event, RLock, Thread
from time import monotonic, sleep, time
from typing import Any

import torch

from .algorithms import A3CAlgorithm, OnlineAlgorithm, create_algorithm
from .config import OnlineDRLConfig
from .types import ActionOutput, CompletedTrajectory, Observation


def _project_root() -> Path:
    current = Path(__file__).resolve()
    for parent in current.parents:
        if (parent / "pyproject.toml").exists():
            return parent
    return Path.cwd()


def _resolve_project_path(path: str) -> Path:
    candidate = Path(path).expanduser()
    return candidate if candidate.is_absolute() else _project_root() / candidate


def _clone_state_dict(state: dict[str, Any]) -> dict[str, Any]:
    cloned = {}
    for key, value in state.items():
        if isinstance(value, torch.Tensor):
            cloned[key] = value.detach().cpu().clone()
        else:
            cloned[key] = deepcopy(value)
    return cloned


def canonical_batch_order(
    batch: list[CompletedTrajectory],
) -> list[CompletedTrajectory]:
    """Sort a batch into a stable order before it reaches the optimiser.

    Gradient accumulation sums over the batch and floating-point addition is not
    associative, so an unsorted batch makes even a count-barriered run depend on
    completion order. Sorting on immutable episode identity removes that
    dependence.
    """
    return sorted(batch, key=lambda item: (item.source, item.episode_id))


def collect_batch(
    first_bundle: list[CompletedTrajectory],
    queue: Queue,
    *,
    target: int,
    mode: str,
    max_wait_seconds: float,
    stop_event: Event,
    flush_event: Event,
    poll_seconds: float = 0.05,
) -> tuple[list[CompletedTrajectory], int]:
    """Gather one learner update's worth of episodes.

    Kept as a free function, rather than buried in the runtime, because it is
    the part of the learner whose behaviour decides whether a seed reproduces,
    and it must be testable without starting the runtime's threads competing for
    the same queue.

    In the default ``episodes`` mode the batch boundary is a count, never a
    clock: collection continues until ``target`` episodes are held. That makes
    the training batches a function of the episode stream alone, so a fixed seed
    reproduces identically whether the host is idle or saturated. The
    legacy wall-clock mode stopped at a fixed deadline instead, which under
    load produced batches of anywhere from 0 to 14 episodes in the same
    configuration -- divergence no seed could control.

    ``flush_event`` exists so a caller who knows the episode stream has ended
    can release a short final batch instead of waiting for a count that will
    never arrive.

    Returns the batch and the number of queue items consumed, which the caller
    must acknowledge with ``task_done`` that many times.
    """
    batch = list(first_bundle)
    queue_items = 1

    if mode == "wallclock":
        deadline = monotonic() + max_wait_seconds
        while len(batch) < target and not stop_event.is_set():
            remaining = deadline - monotonic()
            if remaining <= 0:
                break
            try:
                bundle = queue.get(timeout=min(0.25, remaining))
            except Empty:
                continue
            if bundle is None:
                queue.task_done()
                break
            queue_items += 1
            batch.extend(bundle)
        return canonical_batch_order(batch), queue_items

    while len(batch) < target:
        if stop_event.is_set() or flush_event.is_set():
            break
        try:
            bundle = queue.get(timeout=poll_seconds)
        except Empty:
            continue
        if bundle is None:
            queue.task_done()
            break
        queue_items += 1
        batch.extend(bundle)
    return canonical_batch_order(batch), queue_items


class OnlineLearningRuntime:
    """Serve decisions while policy updates run outside the request path."""

    def __init__(self, config: OnlineDRLConfig, logger=None):
        self.config = config
        self.logger = logger
        self.learner: OnlineAlgorithm = create_algorithm(config)
        self.serving: OnlineAlgorithm = create_algorithm(config)
        self.serving.load_model_state_dict(
            _clone_state_dict(self.learner.model_state_dict())
        )
        self.serving_lock = RLock()
        self.learner_lock = RLock()
        self.metrics_lock = RLock()
        self.queue: Queue[list[CompletedTrajectory] | None] = Queue()
        self.stop_event = Event()
        # Released when a caller knows no further episodes will arrive for the
        # current segment, so a short final batch is not stranded waiting for a
        # count that cannot be reached. See _collect_batch.
        self.flush_event = Event()
        self.policy_version = 0
        self.update_count = 0
        # Real episodes drive cold-start decay and represent actual system cost.
        self.completed_episodes = 0
        self.completed_twin_episodes = 0
        self.submitted_episodes = 0
        self.submitted_real_episodes = 0
        self.submitted_twin_episodes = 0
        self._threads: list[Thread] = []
        self._upstream_waiters: list = []
        self._checkpoint_path = _resolve_project_path(config.checkpoint_path)
        self._metrics_log_path = _resolve_project_path(config.metrics_log_path)
        self._checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        self._metrics_log_path.parent.mkdir(parents=True, exist_ok=True)
        if config.auto_resume and self._checkpoint_path.exists():
            self.load_checkpoint()
        elif self.logger:
            self.logger.info(
                "Starting fresh online DRL %s policy; no checkpoint required",
                config.algorithm,
            )
        self._publish_policy()
        worker_count = config.learner_workers if config.algorithm == "A3C" else 1
        for index in range(max(1, worker_count)):
            if config.algorithm == "A3C":
                local_worker = create_algorithm(config)
                target = self._a3c_learner_loop
                args = (local_worker,)
            else:
                target = self._learner_loop
                args = ()
            thread = Thread(
                target=target,
                args=args,
                name=f"DRL-{config.algorithm}-Learner-{index}",
                daemon=True,
            )
            thread.start()
            self._threads.append(thread)

    def heuristic_weight(self) -> float:
        decay = max(1, self.config.heuristic_decay_episodes)
        progress = min(1.0, self.completed_episodes / decay)
        return (
            self.config.heuristic_start_weight
            + progress
            * (self.config.heuristic_end_weight - self.config.heuristic_start_weight)
        )

    def act(
        self, observation: Observation, heuristic_weight: float | None = None
    ) -> ActionOutput:
        if heuristic_weight is None:
            heuristic_weight = self.heuristic_weight()
        with self.serving_lock:
            return self.serving.act(
                observation=observation,
                heuristic_weight=heuristic_weight,
                policy_version=self.policy_version,
                completed_episodes=self.completed_episodes,
                deterministic=self.config.deterministic,
            )

    def snapshot_serving_policy(
        self,
    ) -> tuple[OnlineAlgorithm, int, int]:
        """Return a frozen current policy for on-policy Twin rollouts."""
        with self.serving_lock:
            policy = deepcopy(self.serving)
            version = self.policy_version
            completed = self.completed_episodes
        return policy, version, completed

    def register_upstream_waiter(self, waiter) -> None:
        """Include an augmentation producer in wait-until-idle semantics."""
        self._upstream_waiters.append(waiter)

    def submit(self, trajectory: CompletedTrajectory) -> None:
        self.submit_bundle([trajectory])

    def submit_bundle(self, trajectories: list[CompletedTrajectory]) -> None:
        bundle = [item for item in trajectories if item.steps]
        if not bundle:
            return
        self.submitted_episodes += len(bundle)
        self.submitted_real_episodes += sum(
            item.source == "real" for item in bundle
        )
        self.submitted_twin_episodes += sum(
            item.source == "twin" for item in bundle
        )
        self.queue.put(bundle)

    def _target_batch_size(self) -> int:
        if self.config.algorithm in {"A2C", "A3C", "DQN"}:
            return 1
        return self.config.batch_episodes

    def _collect_batch(
        self, first_bundle: list[CompletedTrajectory]
    ) -> tuple[list[CompletedTrajectory], int]:
        """Delegate to :func:`collect_batch` with this runtime's own queue."""
        return collect_batch(
            first_bundle,
            self.queue,
            target=self._target_batch_size(),
            mode=self.config.batch_mode,
            max_wait_seconds=self.config.max_batch_wait_seconds,
            stop_event=self.stop_event,
            flush_event=self.flush_event,
        )

    @staticmethod
    def _canonical_order(
        batch: list[CompletedTrajectory],
    ) -> list[CompletedTrajectory]:
        """Backwards-compatible alias for :func:`canonical_batch_order`."""
        return canonical_batch_order(batch)

    @staticmethod
    def _source_counts(batch: list[CompletedTrajectory]) -> tuple[int, int]:
        real = sum(item.source == "real" for item in batch)
        twin = sum(item.source == "twin" for item in batch)
        return real, twin

    def _learner_loop(self) -> None:
        while not self.stop_event.is_set():
            try:
                first_bundle = self.queue.get(timeout=0.25)
            except Empty:
                continue
            if first_bundle is None:
                self.queue.task_done()
                break
            batch, queue_items = self._collect_batch(first_bundle)
            try:
                with self.learner_lock:
                    metrics = self.learner.update(
                        batch, current_policy_version=self.policy_version
                    )
                    real_count, twin_count = self._source_counts(batch)
                    self.completed_episodes += real_count
                    self.completed_twin_episodes += twin_count
                    if metrics.get("updated", 0.0) > 0:
                        self.update_count += 1
                        self.policy_version += 1
                        self._publish_policy()
                        if (
                            self.update_count
                            % self.config.checkpoint_interval_updates
                            == 0
                        ):
                            self.save_checkpoint()
                self._write_training_metrics(batch, metrics)
            except Exception:
                if self.logger:
                    self.logger.exception("Online DRL learner update failed")
            finally:
                for _ in range(queue_items):
                    self.queue.task_done()

    def _a3c_learner_loop(self, local_worker: OnlineAlgorithm) -> None:
        if not isinstance(local_worker, A3CAlgorithm):
            raise TypeError("A3C learner worker has the wrong algorithm type")
        if not isinstance(self.learner, A3CAlgorithm):
            raise TypeError("A3C shared learner has the wrong algorithm type")
        while not self.stop_event.is_set():
            try:
                bundle = self.queue.get(timeout=0.25)
            except Empty:
                continue
            if bundle is None:
                self.queue.task_done()
                break
            batch = list(bundle)
            try:
                with self.learner_lock:
                    state = _clone_state_dict(self.learner.model_state_dict())
                local_worker.load_model_state_dict(state)
                gradients, metrics = local_worker.compute_gradients(batch)
                with self.learner_lock:
                    real_count, twin_count = self._source_counts(batch)
                    self.completed_episodes += real_count
                    self.completed_twin_episodes += twin_count
                    if metrics.get("updated", 0.0) > 0:
                        self.learner.apply_gradients(gradients)
                        self.update_count += 1
                        self.policy_version += 1
                        self._publish_policy()
                        if (
                            self.update_count
                            % self.config.checkpoint_interval_updates
                            == 0
                        ):
                            self.save_checkpoint()
                self._write_training_metrics(batch, metrics)
            except Exception:
                if self.logger:
                    self.logger.exception("Online A3C learner update failed")
            finally:
                self.queue.task_done()

    def _publish_policy(self) -> None:
        state = _clone_state_dict(self.learner.model_state_dict())
        with self.serving_lock:
            self.serving.load_model_state_dict(state)

    def _write_training_metrics(
        self,
        batch: list[CompletedTrajectory],
        metrics: dict[str, float],
    ) -> None:
        real_count, twin_count = self._source_counts(batch)
        weight_sum = sum(max(0.0, item.sample_weight) for item in batch)
        record = {
            "timestamp_ms": time() * 1000,
            "algorithm": self.config.algorithm,
            "policy_version": self.policy_version,
            "update_count": self.update_count,
            "completed_real_episodes": self.completed_episodes,
            "completed_twin_episodes": self.completed_twin_episodes,
            "batch_episode_ids": [item.episode_id for item in batch],
            "batch_real_episodes": real_count,
            "batch_twin_episodes": twin_count,
            "mean_reward": sum(item.reward for item in batch) / len(batch),
            "weighted_mean_reward": (
                sum(item.reward * item.sample_weight for item in batch)
                / max(weight_sum, 1e-8)
            ),
            "mean_sample_weight": weight_sum / len(batch),
            **metrics,
        }
        with self.metrics_lock:
            with self._metrics_log_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, sort_keys=True) + "\n")
        if self.logger:
            self.logger.info(
                "Online DRL %s update=%d policy=%d real=%d twin=%d reward=%.4f",
                self.config.algorithm,
                self.update_count,
                self.policy_version,
                self.completed_episodes,
                self.completed_twin_episodes,
                record["weighted_mean_reward"],
            )

    def save_checkpoint(self) -> None:
        with self.learner_lock:
            payload = {
                "format_version": 2,
                "algorithm": self.config.algorithm,
                "config": self.config.to_dict(),
                "policy_version": self.policy_version,
                "update_count": self.update_count,
                "completed_episodes": self.completed_episodes,
                "completed_twin_episodes": self.completed_twin_episodes,
                "learner": self.learner.checkpoint_state(),
                "saved_at_ms": time() * 1000,
            }
            temporary = self._checkpoint_path.with_suffix(
                self._checkpoint_path.suffix + ".tmp"
            )
            torch.save(payload, temporary)
            os.replace(temporary, self._checkpoint_path)

    def load_checkpoint(self) -> None:
        payload = torch.load(
            self._checkpoint_path,
            map_location=self.learner.device,
            weights_only=False,
        )
        algorithm = str(payload.get("algorithm", "")).upper()
        if algorithm != self.config.algorithm:
            raise ValueError(
                f"Checkpoint algorithm {algorithm} does not match "
                f"{self.config.algorithm}"
            )
        self.learner.load_checkpoint_state(payload["learner"])
        self.policy_version = int(payload.get("policy_version", 0))
        self.update_count = int(payload.get("update_count", 0))
        self.completed_episodes = int(payload.get("completed_episodes", 0))
        self.completed_twin_episodes = int(
            payload.get("completed_twin_episodes", 0)
        )
        if self.logger:
            self.logger.info(
                "Resumed online DRL checkpoint %s at policy version %d",
                self._checkpoint_path,
                self.policy_version,
            )

    def flush_batch(self) -> None:
        """Release a short final batch instead of waiting for a full one.

        Under the default ``episodes`` batching mode a learner holding fewer
        than ``batch_episodes`` episodes will keep holding them until more
        arrive. A caller that knows the stream has ended calls this to have the
        partial batch trained and acknowledged, after which the queue drains.

        Safe to call at any time and idempotent: it only affects batches
        collected *after* the call, and it is cleared by :meth:`clear_flush`.
        """
        self.flush_event.set()

    def clear_flush(self) -> None:
        """Resume full-batch collection after :meth:`flush_batch`."""
        self.flush_event.clear()

    def wait_until_idle(self, timeout: float = 10.0) -> bool:
        deadline = monotonic() + timeout
        for waiter in list(self._upstream_waiters):
            remaining = deadline - monotonic()
            if remaining <= 0 or not waiter(remaining):
                return False
        while monotonic() < deadline:
            if self.queue.unfinished_tasks == 0:
                return True
            sleep(0.02)
        return False

    def close(self) -> None:
        if self.stop_event.is_set():
            return
        # Release any partial batch before waiting, otherwise a learner sitting
        # one episode short of a full batch would hold the queue open and every
        # run would pay the full idle timeout at shutdown.
        self.flush_batch()
        self.wait_until_idle(
            timeout=max(5.0, self.config.max_batch_wait_seconds + 5.0)
        )
        self.stop_event.set()
        for _ in self._threads:
            self.queue.put(None)
        for thread in self._threads:
            thread.join(timeout=2.0)
        try:
            self.save_checkpoint()
        except Exception:
            if self.logger:
                self.logger.exception("Unable to save final DRL checkpoint")
