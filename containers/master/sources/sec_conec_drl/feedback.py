"""Real-system feedback tracking and reward construction."""

from __future__ import annotations

import json
import math
import pickle
import statistics
from collections import defaultdict
from pathlib import Path
from threading import RLock, Timer
from time import time
from typing import Any
from uuid import uuid4

from .config import OnlineDRLConfig
from .reward import calculate_reward
from .runtime import OnlineLearningRuntime, _resolve_project_path
from .types import CompletedTrajectory, PlacementEpisode

DRL_METADATA_KEY = "_secconec_drl"


def safe_payload_size(value: Any) -> int:
    try:
        return len(pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL))
    except Exception:
        return 0


def _median(values: list[float], default: float = 0.0) -> float:
    return float(statistics.median(values)) if values else default


class OnlineFeedbackManager:
    """Correlate placements, real requests, metrics and terminal rewards."""

    def __init__(
        self,
        config: OnlineDRLConfig,
        runtime: OnlineLearningRuntime,
        logger=None,
        twin_manager=None,
    ):
        self.config = config
        self.runtime = runtime
        self.logger = logger
        self.twin_manager = twin_manager
        self.lock = RLock()
        self.episodes: dict[str, PlacementEpisode] = {}
        self.requests: dict[str, dict[str, Any]] = {}
        self.task_metrics: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.finalize_timers: dict[str, Timer] = {}
        self.timeout_timers: dict[str, Timer] = {}
        self.experience_log_path = _resolve_project_path(
            config.experience_log_path
        )
        self.experience_log_path.parent.mkdir(parents=True, exist_ok=True)

    def register_episode(self, episode: PlacementEpisode) -> None:
        with self.lock:
            self.episodes[episode.user_id] = episode

    def start_request(self, user, data: dict[str, Any]) -> str | None:
        with self.lock:
            episode = self.episodes.get(user.componentID)
            if episode is None:
                return None
            request_id = uuid4().hex
            dispatch_ms = time() * 1000
            metadata = {
                "request_id": request_id,
                "episode_id": episode.episode_id,
                "user_id": user.componentID,
                "dispatch_ms": dispatch_ms,
                "policy_version": (
                    max(step.policy_version for step in episode.steps)
                    if episode.steps else self.runtime.policy_version
                ),
            }
            data[DRL_METADATA_KEY] = metadata
            self.requests[request_id] = {
                **metadata,
                "input_bytes": safe_payload_size(data.get("sensoryData")),
                "expected_task_metrics": len(episode.steps),
                "final_received": False,
            }
            timeout_timer = Timer(
                self.config.request_timeout_seconds,
                self._timeout_request,
                args=(request_id,),
            )
            timeout_timer.daemon = True
            self.timeout_timers[request_id] = timeout_timer
            timeout_timer.start()
            self._expire_requests(dispatch_ms)
            return request_id

    def record_task_metric(
        self, metric: dict[str, Any]
    ) -> CompletedTrajectory | None:
        request_id = metric.get("requestID")
        if not request_id:
            return None
        with self.lock:
            request = self.requests.get(request_id)
            if request is None:
                return None
            self.task_metrics[request_id].append(dict(metric))
            if not request.get("final_received", False):
                return None
            expected = int(request.get("expected_task_metrics", 0))
            if len(self.task_metrics[request_id]) < expected:
                return None
            return self._finalize_request_locked(request_id)

    def finish_request(
        self,
        user,
        data: dict[str, Any],
        actor_snapshot: list[dict[str, float]],
        success: bool = True,
    ) -> CompletedTrajectory | None:
        metadata = data.get(DRL_METADATA_KEY, {})
        request_id = metadata.get("request_id")
        if not request_id:
            return None
        with self.lock:
            request = self.requests.get(request_id)
            episode = self.episodes.get(user.componentID)
            if request is None or episode is None or episode.finalized:
                return None
            request.update({
                "final_received": True,
                "completed_ms": time() * 1000,
                "output_bytes": safe_payload_size(data.get("finalResult")),
                "success": bool(success),
                "actor_snapshot": list(actor_snapshot),
            })
            expected = int(request.get("expected_task_metrics", 0))
            if len(self.task_metrics[request_id]) >= expected:
                return self._finalize_request_locked(request_id)
            timer = Timer(
                self.config.metric_grace_seconds,
                self._finalize_after_grace,
                args=(request_id,),
            )
            timer.daemon = True
            previous = self.finalize_timers.pop(request_id, None)
            if previous is not None:
                previous.cancel()
            self.finalize_timers[request_id] = timer
            timer.start()
            return None

    def _finalize_after_grace(self, request_id: str) -> None:
        """End a request whose grace window closed, honestly.

        A final result arrived but fewer task metrics than the placement
        expected. The old code finalised anyway, so the reward and the
        processing/network split were computed from an incomplete metric set
        and the missing metrics were dropped when they eventually arrived.
        Instead, complete requests finalise normally and incomplete ones are
        recorded as failures: the measured response time is kept, but nothing
        metric-derived is invented and ``success`` is false.
        """
        with self.lock:
            request = self.requests.get(request_id)
            if request is None or not request.get("final_received", False):
                return
            received = len(self.task_metrics.get(request_id, []))
            expected = int(request.get("expected_task_metrics", 0))
            if received >= expected:
                self._finalize_request_locked(request_id)
                return
            reason = (
                "incomplete task metrics: {} of {} arrived before the "
                "{}s grace window closed".format(
                    received, expected, self.config.metric_grace_seconds))
            if self.logger:
                self.logger.warning(
                    "Online DRL episode request %s %s; recording a failure "
                    "instead of a reward from partial metrics",
                    request_id, reason,
                )
            self._finalize_request_locked(
                request_id, incomplete_reason=reason)

    def _timeout_request(self, request_id: str) -> None:
        with self.lock:
            request = self.requests.get(request_id)
            if request is None or request.get("final_received", False):
                return
            request.update({
                "final_received": True,
                "completed_ms": time() * 1000,
                "output_bytes": 0,
                "success": False,
                "timed_out": True,
                "failure_reason": "request timeout",
                "actor_snapshot": [],
            })
            self._finalize_request_locked(request_id)

    def _finalize_request_locked(
        self, request_id: str, incomplete_reason: str | None = None
    ) -> CompletedTrajectory | None:
        request = self.requests.pop(request_id, None)
        metrics = self.task_metrics.pop(request_id, [])
        timer = self.finalize_timers.pop(request_id, None)
        if timer is not None:
            timer.cancel()
        timeout_timer = self.timeout_timers.pop(request_id, None)
        if timeout_timer is not None:
            timeout_timer.cancel()
        if request is None:
            return None
        episode = self.episodes.get(str(request["user_id"]))
        if episode is None or episode.finalized:
            return None
        expected = int(request.get("expected_task_metrics", 0))
        if incomplete_reason is None and len(metrics) < expected:
            # Only a complete episode is finalised with a metric-derived
            # reward; a partial one is recorded as a failure instead, under the
            # reason already on the request (a timeout) when there is one.
            incomplete_reason = str(
                request.get("failure_reason")
                or "incomplete task metrics: {} of {} arrived".format(
                    len(metrics), expected))
        result = self._request_result(
            episode=episode,
            request=request,
            task_metrics=metrics,
            actor_snapshot=request.get("actor_snapshot", []),
            completed_ms=float(request.get("completed_ms", time() * 1000)),
            output_bytes=int(request.get("output_bytes", 0)),
            success=bool(request.get("success", False)),
            incomplete_reason=incomplete_reason,
        )
        episode.request_results.append(result)
        required = self.config.feedback_samples_per_placement
        if len(episode.request_results) < required:
            return None
        aggregate = self._aggregate_results(
            episode.request_results[:required]
        )
        del episode.request_results[:required]
        reward = calculate_reward(self.config, aggregate)
        episode.feedback_updates += 1
        maximum = self.config.max_feedback_updates_per_placement
        if not self.config.learn_every_result:
            episode.finalized = True
        elif maximum > 0 and episode.feedback_updates >= maximum:
            episode.finalized = True
        trajectory = CompletedTrajectory(
            episode_id=f"{episode.episode_id}:{episode.feedback_updates}",
            user_id=episode.user_id,
            application_name=episode.application_name,
            algorithm=episode.algorithm,
            steps=episode.steps,
            reward=reward,
            metrics=aggregate,
        )
        self._write_experience(episode, trajectory)
        if self.twin_manager is not None:
            self.twin_manager.process_real(episode, trajectory)
        else:
            self.runtime.submit(trajectory)
        if self.logger:
            self.logger.info(
                "Online DRL feedback episode=%s response=%.2fms "
                "tasks=%d/%d reward=%.4f",
                episode.episode_id,
                aggregate["response_time_ms"],
                int(aggregate["task_metric_count"]),
                int(request.get("expected_task_metrics", 0)),
                reward,
            )
        return trajectory

    def fail_user(
        self, user_id: str, reason: str
    ) -> CompletedTrajectory | None:
        with self.lock:
            episode = self.episodes.get(user_id)
            if episode is None or episode.finalized:
                return None
            pending = [
                request_id
                for request_id, request in self.requests.items()
                if str(request.get("user_id")) == str(user_id)
            ]
            for request_id in pending:
                self.requests.pop(request_id, None)
                self.task_metrics.pop(request_id, None)
                timer = self.finalize_timers.pop(request_id, None)
                if timer is not None:
                    timer.cancel()
                timeout_timer = self.timeout_timers.pop(request_id, None)
                if timeout_timer is not None:
                    timeout_timer.cancel()
            episode.finalized = True
            # A failure is a record, not a measurement. The old code wrote the
            # 600 s request timeout into response_time_ms and network_wait_ms
            # as if the request had been observed taking that long, and then
            # skipped the record entirely if a sample already existed. Nothing
            # here is a measured latency: the timing fields are zero and the
            # record is marked as a failure so no consumer can average it into
            # a response-time distribution.
            metrics = {
                "success": False,
                "failure": True,
                "measured": False,
                "incomplete": True,
                "failure_reason": reason,
                "request_count": len(pending),
                "response_time_ms": 0.0,
                "processing_time_ms": 0.0,
                "critical_processing_time_ms": 0.0,
                "network_wait_ms": 0.0,
                "load_imbalance": self._assignment_imbalance(
                    episode.assignments, len(episode.actor_host_ids)
                ),
                "placement_imbalance": self._assignment_imbalance(
                    episode.assignments, len(episode.actor_host_ids)
                ),
                "overload_ratio": 0.0,
                "task_metric_count": 0,
                "process_cpu_time_ms": 0.0,
                "max_process_memory_bytes": 0.0,
                "input_bytes": 0,
                "output_bytes": 0,
            }
            reward = calculate_reward(self.config, metrics)
            already_learned = episode.feedback_updates > 0
            trajectory = CompletedTrajectory(
                episode_id=episode.episode_id,
                user_id=episode.user_id,
                application_name=episode.application_name,
                algorithm=episode.algorithm,
                # A placement that already produced a training sample is not
                # turned into a second one from the same steps; the failure is
                # still written to the experience log below, which is what the
                # old early return dropped.
                steps=[] if already_learned else episode.steps,
                reward=reward,
                metrics=metrics,
            )
            self._write_experience(episode, trajectory)
            if already_learned:
                if self.logger:
                    self.logger.info(
                        "Online DRL episode=%s failed after %d sample(s) "
                        "(reason=%s); the failure is recorded, not re-learned",
                        episode.episode_id, episode.feedback_updates, reason)
                return trajectory
            if self.twin_manager is not None:
                self.twin_manager.process_real(episode, trajectory)
            else:
                self.runtime.submit(trajectory)
            return trajectory

    def _request_result(
        self,
        episode: PlacementEpisode,
        request: dict[str, Any],
        task_metrics: list[dict[str, Any]],
        actor_snapshot: list[dict[str, float]],
        completed_ms: float,
        output_bytes: int,
        success: bool,
        incomplete_reason: str | None = None,
    ) -> dict[str, Any]:
        response_time = max(0.0, completed_ms - request["dispatch_ms"])
        if incomplete_reason is not None:
            # The response time above is measured (dispatch -> final), but
            # every metric-derived field would be computed from a partial set:
            # the critical path would understate, and "network wait" would
            # absorb the missing processing. Record the failure instead of a
            # fabricated breakdown.
            return {
                "success": False,
                "incomplete": True,
                "failure": True,
                "measured": False,
                "failure_reason": str(incomplete_reason),
                "response_time_ms": response_time,
                "processing_time_ms": 0.0,
                "critical_processing_time_ms": 0.0,
                "network_wait_ms": 0.0,
                "load_imbalance": 0.0,
                "placement_imbalance": self._assignment_imbalance(
                    episode.assignments, len(episode.actor_host_ids)
                ),
                "overload_ratio": 0.0,
                "task_metric_count": len(task_metrics),
                "missing_task_metrics": max(
                    0,
                    int(request.get("expected_task_metrics", 0))
                    - len(task_metrics),
                ),
                "process_cpu_time_ms": 0.0,
                "max_process_memory_bytes": 0.0,
                "input_bytes": int(request.get("input_bytes", 0)),
                "output_bytes": int(output_bytes),
                "request_id": request["request_id"],
                "task_metrics": [dict(metric) for metric in task_metrics],
            }
        processing_by_task: dict[str, list[float]] = defaultdict(list)
        processing_by_actor: dict[str, float] = defaultdict(float)
        processing_sum = 0.0
        process_cpu_sum = 0.0
        maximum_process_memory = 0.0
        overloaded_hosts: set[str] = set()
        for metric in task_metrics:
            processing = max(0.0, float(metric.get("processingMs", 0.0)))
            task_name = str(metric.get("taskName", "unknown"))
            actor_host_id = str(metric.get("actorHostID", "unknown"))
            processing_by_task[task_name].append(processing)
            processing_by_actor[actor_host_id] += processing
            processing_sum += processing
            process_cpu_sum += max(
                0.0, float(metric.get("processCpuMs", 0.0))
            )
            maximum_process_memory = max(
                maximum_process_memory,
                float(metric.get("processMemoryBytes", 0.0)),
            )
            if (
                float(metric.get("systemCpuUtilization", 0.0))
                >= self.config.max_cpu_utilization
                or float(metric.get("systemMemoryUtilization", 0.0))
                >= self.config.max_memory_utilization
            ):
                overloaded_hosts.add(actor_host_id)
        per_task = {
            task: _median(values) for task, values in processing_by_task.items()
        }
        critical_processing = self._critical_path_processing(
            episode, per_task
        )
        network_wait = max(0.0, response_time - critical_processing)
        for actor in actor_snapshot:
            if (
                actor.get("cpu_utilization", 0.0)
                >= self.config.max_cpu_utilization
                or actor.get("memory_utilization", 0.0)
                >= self.config.max_memory_utilization
            ):
                overloaded_hosts.add(str(actor.get("host_id", "unknown")))
        actor_count = max(
            len(episode.actor_host_ids),
            len({str(actor.get("host_id")) for actor in actor_snapshot}),
            1,
        )
        overload_ratio = len(overloaded_hosts) / actor_count
        runtime_imbalance = self._runtime_load_imbalance(
            episode.actor_host_ids, processing_by_actor
        )
        return {
            "success": bool(success),
            "response_time_ms": response_time,
            "processing_time_ms": processing_sum,
            "critical_processing_time_ms": critical_processing,
            "network_wait_ms": network_wait,
            "load_imbalance": runtime_imbalance,
            "placement_imbalance": self._assignment_imbalance(
                episode.assignments, len(episode.actor_host_ids)
            ),
            "overload_ratio": overload_ratio,
            "task_metric_count": len(task_metrics),
            "process_cpu_time_ms": process_cpu_sum,
            "max_process_memory_bytes": maximum_process_memory,
            "input_bytes": int(request.get("input_bytes", 0)),
            "output_bytes": int(output_bytes),
            "request_id": request["request_id"],
            "task_metrics": [dict(metric) for metric in task_metrics],
        }

    @staticmethod
    def _runtime_load_imbalance(
        actor_host_ids: list[str], processing_by_actor: dict[str, float]
    ) -> float:
        if len(actor_host_ids) <= 1:
            return 0.0
        loads = [
            max(0.0, processing_by_actor.get(str(host_id), 0.0))
            for host_id in actor_host_ids
        ]
        average = sum(loads) / len(loads)
        if average <= 0.0:
            return 0.0
        variance = sum((load - average) ** 2 for load in loads) / len(loads)
        return math.sqrt(variance) / average

    @staticmethod
    def _assignment_imbalance(
        assignments: list[int], actor_count: int
    ) -> float:
        if actor_count <= 1:
            return 0.0
        counts = [0 for _ in range(actor_count)]
        for actor_index in assignments:
            if 0 <= actor_index < actor_count:
                counts[actor_index] += 1
        average = sum(counts) / actor_count
        if average == 0:
            return 0.0
        variance = sum((count - average) ** 2 for count in counts) / actor_count
        return math.sqrt(variance) / average

    @staticmethod
    def _critical_path_processing(
        episode: PlacementEpisode, per_task: dict[str, float]
    ) -> float:
        memo: dict[str, float] = {}

        def visit(task_name: str, visiting: set[str]) -> float:
            if task_name in memo:
                return memo[task_name]
            if task_name in visiting:
                return per_task.get(task_name, 0.0)
            parents = episode.task_dependencies.get(task_name, [])
            parent_cost = max(
                (visit(parent, visiting | {task_name}) for parent in parents),
                default=0.0,
            )
            memo[task_name] = parent_cost + per_task.get(task_name, 0.0)
            return memo[task_name]

        return max(
            (visit(task, set()) for task in episode.task_order),
            default=0.0,
        )

    @staticmethod
    def _aggregate_results(results: list[dict[str, Any]]) -> dict[str, Any]:
        numeric_keys = {
            "response_time_ms",
            "processing_time_ms",
            "critical_processing_time_ms",
            "network_wait_ms",
            "load_imbalance",
            "placement_imbalance",
            "overload_ratio",
            "task_metric_count",
            "process_cpu_time_ms",
            "max_process_memory_bytes",
            "input_bytes",
            "output_bytes",
        }
        aggregate: dict[str, Any] = {
            "success": all(result.get("success", False) for result in results),
            "sample_count": len(results),
            "request_ids": [result.get("request_id") for result in results],
            "task_metrics": [
                dict(metric)
                for result in results
                for metric in result.get("task_metrics", [])
            ],
            # Disclosure: an aggregate that mixes a failure in must say so,
            # otherwise a consumer sees only a lower success flag and cannot
            # tell an incomplete episode from a slow one.
            "incomplete": any(
                bool(result.get("incomplete")) for result in results),
            "measured": all(
                bool(result.get("measured", True)) for result in results),
            "failure": any(
                bool(result.get("failure")) for result in results),
            "missing_task_metrics": sum(
                int(result.get("missing_task_metrics", 0))
                for result in results),
        }
        failure_reasons = [
            str(result["failure_reason"])
            for result in results
            if result.get("failure_reason")
        ]
        if failure_reasons:
            aggregate["failure_reason"] = failure_reasons[0]
        for key in numeric_keys:
            aggregate[key] = _median([
                float(result.get(key, 0.0)) for result in results
            ])
        return aggregate

    def _reward(self, metrics: dict[str, Any]) -> float:
        return calculate_reward(self.config, metrics)

    def _write_experience(
        self,
        episode: PlacementEpisode,
        trajectory: CompletedTrajectory,
    ) -> None:
        record = {
            "timestamp_ms": time() * 1000,
            "episode_id": trajectory.episode_id,
            "placement_episode_id": episode.episode_id,
            "user_id": episode.user_id,
            "application": episode.application_name,
            "algorithm": episode.algorithm,
            "actor_host_ids": episode.actor_host_ids,
            "assignments": episode.assignments,
            "policy_versions": [
                step.policy_version for step in episode.steps
            ],
            "reward": trajectory.reward,
            "source": trajectory.source,
            "sample_weight": trajectory.sample_weight,
            "metrics": trajectory.metrics,
            # Disclosure for the repaired objective: which reward definition
            # produced this record, at which bound, and how often the bound bound
            # rather than yielded. In "penalty" mode the two counts are zero by
            # construction, because no constraint is consulted.
            "shaping": {
                "mode": self.config.reward_shaping_mode,
                "epsilon": self.config.reward_shaping_epsilon,
                "constraint_blocks": int(episode.constraint_blocks),
                "constraint_yield_steps": int(episode.constraint_yield_steps),
                "placement_steps": len(episode.assignments),
            },
        }
        with self.experience_log_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, sort_keys=True) + "\n")

    def close(self) -> None:
        """Cancel outstanding feedback timers during Master shutdown."""
        with self.lock:
            for timer in self.finalize_timers.values():
                timer.cancel()
            for timer in self.timeout_timers.values():
                timer.cancel()
            self.finalize_timers.clear()
            self.timeout_timers.clear()

    def _expire_requests(self, now_ms: float) -> None:
        """Finalise requests whose timeout has passed, as failures.

        The old code silently dropped them: no failure sample, no log line, so
        an episode that timed out looked like one that was never dispatched.
        """
        timeout_ms = self.config.request_timeout_seconds * 1000
        expired = [
            request_id
            for request_id, request in self.requests.items()
            if now_ms - request["dispatch_ms"] > timeout_ms
        ]
        for request_id in expired:
            request = self.requests.get(request_id)
            if request is None:
                continue
            request.update({
                "final_received": True,
                "completed_ms": now_ms,
                "output_bytes": 0,
                "success": False,
                "timed_out": True,
                "failure_reason": "request timeout",
                "actor_snapshot": [],
            })
            if self.logger:
                self.logger.warning(
                    "Online DRL request %s expired after %.0f ms; recording "
                    "a failure", request_id, timeout_ms)
            self._finalize_request_locked(request_id)
