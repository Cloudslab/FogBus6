"""Background calibration and virtual-rollout orchestration."""

from __future__ import annotations

import json
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Thread
from time import monotonic, sleep, time

from sec_conec_drl.config import OnlineDRLConfig
from sec_conec_drl.reward import calculate_reward
from sec_conec_drl.runtime import OnlineLearningRuntime, _resolve_project_path
from sec_conec_drl.types import CompletedTrajectory, PlacementEpisode, PolicyStep

from .calibrator import TwinCalibrator
from .simulator import TwinSchedulingEnvironment, simulate_fixed_placement
from .types import TwinScenario


class DigitalTwinManager:
    """Use real executions to create confidence-weighted virtual experience."""

    SUPPORTED_ALGORITHMS = {"PPO", "APPO", "IMPALA", "A2C", "A3C", "DQN"}

    def __init__(
        self,
        config: OnlineDRLConfig,
        runtime: OnlineLearningRuntime,
        logger=None,
    ):
        self.config = config
        self.runtime = runtime
        self.logger = logger
        state_path = _resolve_project_path(config.twin_state_path)
        self.log_path = _resolve_project_path(config.twin_metrics_log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.calibrator = TwinCalibrator(config, state_path, logger=logger)
        self.queue: Queue[tuple[PlacementEpisode, CompletedTrajectory] | None] = Queue()
        self.stop_event = Event()
        self.real_jobs = 0
        self.generated_twin_trajectories = 0
        self.rejected_twin_trajectories = 0
        self.thread = Thread(
            target=self._loop,
            name="SecConEC-DigitalTwin",
            daemon=True,
        )
        self.thread.start()
        self.runtime.register_upstream_waiter(self.wait_until_idle)

    def process_real(
        self, episode: PlacementEpisode, trajectory: CompletedTrajectory
    ) -> None:
        trajectory.source = "real"
        trajectory.sample_weight = 1.0
        if not self.config.twin_enabled:
            self.runtime.submit_bundle([trajectory])
            return
        self.real_jobs += 1
        self.queue.put((episode, trajectory))

    def _loop(self) -> None:
        while not self.stop_event.is_set():
            try:
                job = self.queue.get(timeout=0.25)
            except Empty:
                continue
            if job is None:
                self.queue.task_done()
                break
            episode, real_trajectory = job
            try:
                self._process_job(episode, real_trajectory)
            except Exception:
                self.runtime.submit_bundle([real_trajectory])
                if self.logger:
                    self.logger.exception(
                        "Digital Twin augmentation failed; real trajectory retained"
                    )
            finally:
                self.queue.task_done()

    def _process_job(
        self, episode: PlacementEpisode, real_trajectory: CompletedTrajectory
    ) -> None:
        scenario = episode.twin_scenario
        if not isinstance(scenario, TwinScenario):
            self.runtime.submit_bundle([real_trajectory])
            return
        if (
            not real_trajectory.metrics.get("success", False)
            or len(real_trajectory.metrics.get("task_metrics", []))
            < len(episode.steps)
        ):
            # Failed or partial executions remain valuable real negative
            # experience, but they are not trusted to calibrate timing models.
            self.runtime.submit_bundle([real_trajectory])
            return
        scenario.input_bytes = int(real_trajectory.metrics.get("input_bytes", 0))
        pre_calibration = simulate_fixed_placement(
            scenario,
            self.calibrator,
            self.config,
            episode.assignments,
        )
        calibration = self.calibrator.observe_real(
            episode,
            real_trajectory,
            pre_calibration.metrics,
        )
        twin_trajectories: list[CompletedTrajectory] = []
        if (
            calibration.ready
            and self.config.algorithm in self.SUPPORTED_ALGORITHMS
        ):
            policy, policy_version, completed_episodes = (
                self.runtime.snapshot_serving_policy()
            )
            twin_trajectories = self._generate_rollouts(
                episode=episode,
                scenario=scenario,
                policy=policy,
                policy_version=policy_version,
                completed_episodes=completed_episodes,
                rollout_budget=calibration.rollout_budget,
            )
        self.runtime.submit_bundle([real_trajectory, *twin_trajectories])
        self.generated_twin_trajectories += len(twin_trajectories)
        record = {
            "timestamp_ms": time() * 1000,
            "real_episode_id": real_trajectory.episode_id,
            "application": scenario.application_name,
            "model_version": calibration.model_version,
            "prediction_error": calibration.prediction_error,
            "confidence": calibration.confidence,
            "rollout_budget": calibration.rollout_budget,
            "accepted_rollouts": len(twin_trajectories),
            "rejected_rollouts": self.rejected_twin_trajectories,
            "predicted_response_ms_before_calibration": pre_calibration.metrics[
                "response_time_ms"
            ],
            "actual_response_ms": real_trajectory.metrics.get(
                "response_time_ms", 0.0
            ),
        }
        with self.log_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, sort_keys=True) + "\n")
        if self.logger:
            self.logger.info(
                "Digital Twin calibrated version=%d error=%.4f confidence=%.4f "
                "virtual_rollouts=%d",
                calibration.model_version,
                calibration.prediction_error,
                calibration.confidence,
                len(twin_trajectories),
            )

    def _generate_rollouts(
        self,
        episode: PlacementEpisode,
        scenario: TwinScenario,
        policy,
        policy_version: int,
        completed_episodes: int,
        rollout_budget: int,
    ) -> list[CompletedTrajectory]:
        results: list[CompletedTrajectory] = []
        heuristic_weight = self.runtime.heuristic_weight()
        for rollout_index in range(max(0, rollout_budget)):
            environment = TwinSchedulingEnvironment(
                scenario, self.calibrator, self.config
            )
            steps: list[PolicyStep] = []
            while not environment.done:
                task_name = environment.current_task_name
                observation = environment.observe()
                action_output = policy.act(
                    observation=observation,
                    heuristic_weight=heuristic_weight,
                    policy_version=policy_version,
                    completed_episodes=completed_episodes,
                    deterministic=False,
                )
                if not observation.action_mask[action_output.action]:
                    action_output.action = next(
                        index
                        for index, valid in enumerate(observation.action_mask)
                        if valid
                    )
                steps.append(PolicyStep(
                    task_name=task_name,
                    original_task_index=environment.task_original_index(task_name),
                    observation=observation,
                    action=action_output.action,
                    behavior_log_prob=action_output.log_prob,
                    behavior_value=action_output.value,
                    policy_version=policy_version,
                    heuristic_weight=heuristic_weight,
                ))
                environment.apply(action_output.action)
            prediction = environment.simulate()
            if prediction.uncertainty > self.config.twin_max_rollout_uncertainty:
                self.rejected_twin_trajectories += 1
                continue
            sample_weight = self.calibrator.sample_weight(
                prediction.uncertainty
            )
            if sample_weight <= 0.0:
                self.rejected_twin_trajectories += 1
                continue
            metrics = dict(prediction.metrics)
            metrics.update({
                "twin_confidence": prediction.confidence,
                "twin_uncertainty": prediction.uncertainty,
                "twin_model_version": prediction.model_version,
            })
            results.append(CompletedTrajectory(
                episode_id=(
                    f"{episode.episode_id}:twin:{prediction.model_version}:"
                    f"{rollout_index}"
                ),
                user_id=episode.user_id,
                application_name=episode.application_name,
                algorithm=episode.algorithm,
                steps=steps,
                reward=calculate_reward(self.config, metrics),
                metrics=metrics,
                source="twin",
                sample_weight=sample_weight,
                twin_model_version=prediction.model_version,
                model_uncertainty=prediction.uncertainty,
                generated_from_episode_id=episode.episode_id,
            ))
        total_weight = sum(item.sample_weight for item in results)
        cap = self.config.twin_max_total_weight_per_real
        if total_weight > cap:
            scale = cap / total_weight
            for item in results:
                item.sample_weight *= scale
        return results

    def wait_until_idle(self, timeout: float = 10.0) -> bool:
        deadline = monotonic() + timeout
        while monotonic() < deadline:
            if self.queue.unfinished_tasks == 0:
                return True
            sleep(0.02)
        return False

    def close(self) -> None:
        if self.stop_event.is_set():
            return
        self.wait_until_idle(timeout=10.0)
        self.stop_event.set()
        self.queue.put(None)
        self.thread.join(timeout=2.0)
        try:
            self.calibrator.save()
        except Exception:
            if self.logger:
                self.logger.exception("Unable to save Digital Twin state")
