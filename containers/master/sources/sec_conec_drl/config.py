"""Configuration for the native online DRL scheduler.

The online scheduler intentionally does not depend on Gym/Gymnasium.  It is
configured from Master CLI arguments, process environment variables, or the
Master ``.env`` file, in that precedence order.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from dotenv import dotenv_values


def _as_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on", "y"}


_BATCH_MODES = {"episodes", "wallclock"}

ADVANTAGE_NORMALIZATION_MODES = {"auto", "on", "off"}


def _as_advantage_normalization(value: Any) -> str:
    """Normalise the advantage-normalisation setting, rejecting typos.

    ``auto`` keeps each algorithm's shipped behaviour, ``on``/``off`` apply to
    every arm. A silent fallback here would make an E4 comparability fix
    invisible --- exactly the class of defect it exists to remove.
    """
    if value is None:
        return "auto"
    if isinstance(value, bool):
        return "on" if value else "off"
    mode = str(value).strip().lower()
    if mode in {"", "auto"}:
        return "auto"
    if mode in {"on", "true", "yes", "1"}:
        return "on"
    if mode in {"off", "false", "no", "0"}:
        return "off"
    raise ValueError(
        "advantage_normalization must be one of "
        f"{sorted(ADVANTAGE_NORMALIZATION_MODES)}, got {value!r}"
    )


def _as_batch_mode(value: Any) -> str:
    """Normalise the batch-completion mode, rejecting typos loudly.

    A silent fallback here would reintroduce exactly the nondeterminism the
    ``episodes`` mode exists to remove, and it would do so invisibly: the run
    would simply train on different batches.
    """
    if value is None:
        return "episodes"
    mode = str(value).strip().lower()
    if mode not in _BATCH_MODES:
        raise ValueError(
            f"unknown batch mode {value!r}; expected one of {sorted(_BATCH_MODES)}"
        )
    return mode


def _pick(parsed_args: Any, arg_name: str, env: dict[str, Any],
          env_name: str, default: Any) -> Any:
    if parsed_args is not None and hasattr(parsed_args, arg_name):
        value = getattr(parsed_args, arg_name)
        if value is not None:
            return value
    if env_name in os.environ:
        return os.environ[env_name]
    value = env.get(env_name)
    return default if value in {None, ""} else value


@dataclass(slots=True)
class OnlineDRLConfig:
    """Runtime and learning settings for online scheduling."""

    algorithm: str = "PPO"
    device: str = "cpu"
    checkpoint_path: str = "output/drl-online/ppo.pt"
    experience_log_path: str = "output/drl-online/experience.jsonl"
    metrics_log_path: str = "output/drl-online/training.jsonl"
    auto_resume: bool = True
    seed: int = 7

    hidden_dim: int = 128
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_ratio: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    update_epochs: int = 4
    batch_episodes: int = 4
    max_batch_wait_seconds: float = 5.0
    # How the learner decides a batch is complete.
    #
    # ``episodes`` (default): wait until ``batch_episodes`` completed placements
    #   have arrived. The batch boundary is then a function of the episode
    #   stream alone, so a fixed seed reproduces bit-identically regardless of
    #   host load. This is the FogBus6 default.
    #
    # ``wallclock``: the historical behaviour, which stopped collecting at a
    #   wall-clock deadline. Under CPU contention a run then trained on
    #   variable-sized batches -- 0 to 14 episodes per update were observed on
    #   the deployed pilot -- so two runs of the same configuration could
    #   diverge without any change in the episode stream. Retained only for
    #   matching legacy wall-clock deadline batches.
    batch_mode: str = "episodes"
    learner_workers: int = 2
    max_policy_lag: int = 32

    # Advantage normalisation in the policy-gradient term.
    #
    # ``auto`` (default) keeps each algorithm's shipped semantics:
    #   PPO/APPO divide the advantage by its batch standard deviation before
    #   the policy gradient; A2C/A3C/IMPALA use it raw (IMPALA's is the
    #   V-trace policy advantage). That difference is not cosmetic: PPO is
    #   scale-invariant to the reward while the others are not, and at this
    #   reward scale (log1p-compressed costs inside a [-10, 10] clip, with a
    #   failure penalty far from the success band) the raw-advantage arms can
    #   sit at the uniform-random policy. E4 compared them anyway, so its
    #   per-algorithm spread mixes an optimisation difference with a
    #   normalisation difference.
    #
    # ``off`` makes every arm use the raw advantage --- the shipped
    #   behaviour of A2C/A3C/IMPALA --- which is the comparable configuration
    #   at this reward scale.
    # ``on`` normalises every arm, which is the other comparable
    #   configuration (PPO's shipped behaviour).
    #
    # A fair E4 must pick one of these for all four arms and report it; the
    # default ``auto`` is retained only so historical runs reproduce.
    advantage_normalization: str = "auto"

    replay_capacity: int = 20_000
    replay_batch_size: int = 64
    dqn_target_sync_updates: int = 20
    dqn_epsilon_start: float = 0.35
    dqn_epsilon_end: float = 0.05
    dqn_epsilon_decay_episodes: int = 500

    # Direct cold start: a safe heuristic is added to the learned policy logits
    # and decays as real completed placements accumulate. The neural policy is
    # active from episode zero and receives every real trajectory.
    heuristic_start_weight: float = 4.0
    heuristic_end_weight: float = 0.15
    heuristic_decay_episodes: int = 250
    action_temperature: float = 1.0
    deterministic: bool = False

    feedback_samples_per_placement: int = 1
    learn_every_result: bool = True
    max_feedback_updates_per_placement: int = 0
    request_timeout_seconds: float = 600.0
    metric_grace_seconds: float = 1.0
    checkpoint_interval_updates: int = 1
    max_cpu_utilization: float = 0.99
    max_memory_utilization: float = 0.99


    # Live Digital Twin. Real container executions calibrate an in-memory
    # simulator; the current policy then produces confidence-weighted virtual
    # trajectories in the background to improve real-world sample efficiency.
    twin_enabled: bool = True
    twin_state_path: str = "output/drl-online/twin-state.json"
    twin_metrics_log_path: str = "output/drl-online/twin-training.jsonl"
    twin_auto_resume: bool = True
    twin_model_members: int = 5
    twin_bootstrap_probability: float = 0.8
    twin_calibration_rate: float = 0.25
    twin_error_ema_rate: float = 0.2
    twin_error_sensitivity: float = 2.0
    twin_warmup_real_episodes: int = 3
    twin_min_confidence: float = 0.35
    twin_min_rollouts_per_real: int = 2
    twin_max_rollouts_per_real: int = 16
    twin_max_rollout_uncertainty: float = 0.65
    twin_min_sample_weight: float = 0.05
    twin_max_sample_weight: float = 0.50
    twin_max_total_weight_per_real: float = 2.0
    twin_max_policy_lag: int = 1
    twin_state_save_interval: int = 1

    reward_response_weight: float = 1.0
    reward_processing_weight: float = 0.15
    reward_network_weight: float = 0.20
    reward_imbalance_weight: float = 0.25
    reward_overload_weight: float = 0.50
    reward_success_bonus: float = 1.0
    reward_failure_penalty: float = 5.0
    reward_time_scale_ms: float = 1000.0
    reward_clip: float = 10.0
    # "penalty" prices the shaping terms inside the reward (shipped default).
    # "constraint" removes them from the reward and bounds them on the action
    # set instead, so the learned objective equals the physical objective.
    reward_shaping_mode: str = "penalty"
    reward_shaping_epsilon: float = 0.35

    @classmethod
    def from_sources(cls, parsed_args: Any = None,
                     forced_algorithm: str | None = None) -> "OnlineDRLConfig":
        env = dict(dotenv_values())
        algorithm = forced_algorithm or _pick(
            parsed_args, "drlAlgorithm", env, "MASTER_DRL_ALGORITHM", "PPO"
        )
        algorithm = str(algorithm).upper()
        default_checkpoint = f"output/drl-online/{algorithm.lower()}.pt"
        checkpoint_path = str(_pick(
            parsed_args, "drlCheckpoint", env, "MASTER_DRL_CHECKPOINT",
            default_checkpoint,
        ))
        output_dir = str(Path(checkpoint_path).parent)

        cfg = cls(
            algorithm=algorithm,
            device=str(_pick(parsed_args, "drlDevice", env,
                             "MASTER_DRL_DEVICE", "cpu")),
            checkpoint_path=checkpoint_path,
            experience_log_path=str(_pick(
                parsed_args, "drlExperienceLog", env,
                "MASTER_DRL_EXPERIENCE_LOG",
                str(Path(output_dir) / "experience.jsonl"),
            )),
            metrics_log_path=str(_pick(
                parsed_args, "drlMetricsLog", env,
                "MASTER_DRL_METRICS_LOG",
                str(Path(output_dir) / "training.jsonl"),
            )),
            auto_resume=_as_bool(_pick(
                parsed_args, "drlAutoResume", env,
                "MASTER_DRL_AUTO_RESUME", True), True),
            seed=int(_pick(parsed_args, "drlSeed", env,
                           "MASTER_DRL_SEED", 7)),
            hidden_dim=int(_pick(parsed_args, "drlHiddenDim", env,
                                 "MASTER_DRL_HIDDEN_DIM", 128)),
            learning_rate=float(_pick(
                parsed_args, "drlLearningRate", env,
                "MASTER_DRL_LEARNING_RATE", 3e-4)),
            gamma=float(_pick(parsed_args, "drlGamma", env,
                              "MASTER_DRL_GAMMA", 0.99)),
            gae_lambda=float(_pick(parsed_args, "drlGaeLambda", env,
                                   "MASTER_DRL_GAE_LAMBDA", 0.95)),
            clip_ratio=float(_pick(parsed_args, "drlClipRatio", env,
                                   "MASTER_DRL_CLIP_RATIO", 0.2)),
            entropy_coef=float(_pick(parsed_args, "drlEntropyCoef", env,
                                     "MASTER_DRL_ENTROPY_COEF", 0.01)),
            value_coef=float(_pick(parsed_args, "drlValueCoef", env,
                                   "MASTER_DRL_VALUE_COEF", 0.5)),
            max_grad_norm=float(_pick(
                parsed_args, "drlMaxGradNorm", env,
                "MASTER_DRL_MAX_GRAD_NORM", 0.5)),
            update_epochs=int(_pick(parsed_args, "drlUpdateEpochs", env,
                                    "MASTER_DRL_UPDATE_EPOCHS", 4)),
            batch_episodes=int(_pick(parsed_args, "drlBatchEpisodes", env,
                                     "MASTER_DRL_BATCH_EPISODES", 4)),
            max_batch_wait_seconds=float(_pick(
                parsed_args, "drlMaxBatchWait", env,
                "MASTER_DRL_MAX_BATCH_WAIT_SECONDS", 5.0)),
            batch_mode=_as_batch_mode(_pick(
                parsed_args, "drlBatchMode", env,
                "MASTER_DRL_BATCH_MODE", "episodes")),
            learner_workers=int(_pick(parsed_args, "drlLearnerWorkers", env,
                                      "MASTER_DRL_LEARNER_WORKERS", 2)),
            max_policy_lag=int(_pick(parsed_args, "drlMaxPolicyLag", env,
                                     "MASTER_DRL_MAX_POLICY_LAG", 32)),
            replay_capacity=int(_pick(parsed_args, "drlReplayCapacity", env,
                                      "MASTER_DRL_REPLAY_CAPACITY", 20_000)),
            replay_batch_size=int(_pick(
                parsed_args, "drlReplayBatchSize", env,
                "MASTER_DRL_REPLAY_BATCH_SIZE", 64)),
            dqn_target_sync_updates=int(_pick(
                parsed_args, "drlDqnTargetSync", env,
                "MASTER_DRL_DQN_TARGET_SYNC_UPDATES", 20)),
            dqn_epsilon_start=float(_pick(
                parsed_args, "drlDqnEpsilonStart", env,
                "MASTER_DRL_DQN_EPSILON_START", 0.35)),
            dqn_epsilon_end=float(_pick(
                parsed_args, "drlDqnEpsilonEnd", env,
                "MASTER_DRL_DQN_EPSILON_END", 0.05)),
            dqn_epsilon_decay_episodes=int(_pick(
                parsed_args, "drlDqnEpsilonDecay", env,
                "MASTER_DRL_DQN_EPSILON_DECAY_EPISODES", 500)),
            heuristic_start_weight=float(_pick(
                parsed_args, "drlHeuristicStart", env,
                "MASTER_DRL_HEURISTIC_START_WEIGHT", 4.0)),
            heuristic_end_weight=float(_pick(
                parsed_args, "drlHeuristicEnd", env,
                "MASTER_DRL_HEURISTIC_END_WEIGHT", 0.15)),
            heuristic_decay_episodes=int(_pick(
                parsed_args, "drlHeuristicDecay", env,
                "MASTER_DRL_HEURISTIC_DECAY_EPISODES", 250)),
            action_temperature=float(_pick(
                parsed_args, "drlTemperature", env,
                "MASTER_DRL_ACTION_TEMPERATURE", 1.0)),
            deterministic=_as_bool(_pick(
                parsed_args, "drlDeterministic", env,
                "MASTER_DRL_DETERMINISTIC", False)),
            feedback_samples_per_placement=int(_pick(
                parsed_args, "drlFeedbackSamples", env,
                "MASTER_DRL_FEEDBACK_SAMPLES_PER_PLACEMENT", 1)),
            learn_every_result=_as_bool(_pick(
                parsed_args, "drlLearnEveryResult", env,
                "MASTER_DRL_LEARN_EVERY_RESULT", True), True),
            max_feedback_updates_per_placement=int(_pick(
                parsed_args, "drlMaxFeedbackUpdates", env,
                "MASTER_DRL_MAX_FEEDBACK_UPDATES_PER_PLACEMENT", 0)),
            request_timeout_seconds=float(_pick(
                parsed_args, "drlRequestTimeout", env,
                "MASTER_DRL_REQUEST_TIMEOUT_SECONDS", 600.0)),
            metric_grace_seconds=float(_pick(
                parsed_args, "drlMetricGrace", env,
                "MASTER_DRL_METRIC_GRACE_SECONDS", 1.0)),
            advantage_normalization=_as_advantage_normalization(_pick(
                parsed_args, "drlAdvantageNormalization", env,
                "MASTER_DRL_ADVANTAGE_NORMALIZATION", "auto")),
            checkpoint_interval_updates=int(_pick(
                parsed_args, "drlCheckpointInterval", env,
                "MASTER_DRL_CHECKPOINT_INTERVAL_UPDATES", 1)),
            max_cpu_utilization=float(_pick(
                parsed_args, "drlMaxCpuUtilization", env,
                "MASTER_DRL_MAX_CPU_UTILIZATION", 0.99)),
            max_memory_utilization=float(_pick(
                parsed_args, "drlMaxMemoryUtilization", env,
                "MASTER_DRL_MAX_MEMORY_UTILIZATION", 0.99)),

            twin_enabled=_as_bool(_pick(
                parsed_args, "drlTwinEnabled", env,
                "MASTER_DRL_TWIN_ENABLED", True), True),
            twin_state_path=str(_pick(
                parsed_args, "drlTwinState", env,
                "MASTER_DRL_TWIN_STATE",
                str(Path(output_dir) / "twin-state.json"))),
            twin_metrics_log_path=str(_pick(
                parsed_args, "drlTwinMetricsLog", env,
                "MASTER_DRL_TWIN_METRICS_LOG",
                str(Path(output_dir) / "twin-training.jsonl"))),
            twin_auto_resume=_as_bool(_pick(
                parsed_args, "drlTwinAutoResume", env,
                "MASTER_DRL_TWIN_AUTO_RESUME", True), True),
            twin_model_members=int(_pick(
                parsed_args, "drlTwinMembers", env,
                "MASTER_DRL_TWIN_MODEL_MEMBERS", 5)),
            twin_bootstrap_probability=float(_pick(
                parsed_args, "drlTwinBootstrapProbability", env,
                "MASTER_DRL_TWIN_BOOTSTRAP_PROBABILITY", 0.8)),
            twin_calibration_rate=float(_pick(
                parsed_args, "drlTwinCalibrationRate", env,
                "MASTER_DRL_TWIN_CALIBRATION_RATE", 0.25)),
            twin_error_ema_rate=float(_pick(
                parsed_args, "drlTwinErrorEmaRate", env,
                "MASTER_DRL_TWIN_ERROR_EMA_RATE", 0.2)),
            twin_error_sensitivity=float(_pick(
                parsed_args, "drlTwinErrorSensitivity", env,
                "MASTER_DRL_TWIN_ERROR_SENSITIVITY", 2.0)),
            twin_warmup_real_episodes=int(_pick(
                parsed_args, "drlTwinWarmup", env,
                "MASTER_DRL_TWIN_WARMUP_REAL_EPISODES", 3)),
            twin_min_confidence=float(_pick(
                parsed_args, "drlTwinMinConfidence", env,
                "MASTER_DRL_TWIN_MIN_CONFIDENCE", 0.35)),
            twin_min_rollouts_per_real=int(_pick(
                parsed_args, "drlTwinMinRollouts", env,
                "MASTER_DRL_TWIN_MIN_ROLLOUTS_PER_REAL", 2)),
            twin_max_rollouts_per_real=int(_pick(
                parsed_args, "drlTwinMaxRollouts", env,
                "MASTER_DRL_TWIN_MAX_ROLLOUTS_PER_REAL", 16)),
            twin_max_rollout_uncertainty=float(_pick(
                parsed_args, "drlTwinMaxUncertainty", env,
                "MASTER_DRL_TWIN_MAX_ROLLOUT_UNCERTAINTY", 0.65)),
            twin_min_sample_weight=float(_pick(
                parsed_args, "drlTwinMinWeight", env,
                "MASTER_DRL_TWIN_MIN_SAMPLE_WEIGHT", 0.05)),
            twin_max_sample_weight=float(_pick(
                parsed_args, "drlTwinMaxWeight", env,
                "MASTER_DRL_TWIN_MAX_SAMPLE_WEIGHT", 0.50)),
            twin_max_total_weight_per_real=float(_pick(
                parsed_args, "drlTwinMaxTotalWeight", env,
                "MASTER_DRL_TWIN_MAX_TOTAL_WEIGHT_PER_REAL", 2.0)),
            twin_max_policy_lag=int(_pick(
                parsed_args, "drlTwinMaxPolicyLag", env,
                "MASTER_DRL_TWIN_MAX_POLICY_LAG", 1)),
            twin_state_save_interval=int(_pick(
                parsed_args, "drlTwinSaveInterval", env,
                "MASTER_DRL_TWIN_STATE_SAVE_INTERVAL", 1)),
            reward_response_weight=float(_pick(
                parsed_args, "drlRewardResponseWeight", env,
                "MASTER_DRL_REWARD_RESPONSE_WEIGHT", 1.0)),
            reward_processing_weight=float(_pick(
                parsed_args, "drlRewardProcessingWeight", env,
                "MASTER_DRL_REWARD_PROCESSING_WEIGHT", 0.15)),
            reward_network_weight=float(_pick(
                parsed_args, "drlRewardNetworkWeight", env,
                "MASTER_DRL_REWARD_NETWORK_WEIGHT", 0.20)),
            reward_imbalance_weight=float(_pick(
                parsed_args, "drlRewardImbalanceWeight", env,
                "MASTER_DRL_REWARD_IMBALANCE_WEIGHT", 0.25)),
            reward_overload_weight=float(_pick(
                parsed_args, "drlRewardOverloadWeight", env,
                "MASTER_DRL_REWARD_OVERLOAD_WEIGHT", 0.50)),
            reward_success_bonus=float(_pick(
                parsed_args, "drlRewardSuccessBonus", env,
                "MASTER_DRL_REWARD_SUCCESS_BONUS", 1.0)),
            reward_failure_penalty=float(_pick(
                parsed_args, "drlRewardFailurePenalty", env,
                "MASTER_DRL_REWARD_FAILURE_PENALTY", 5.0)),
            reward_time_scale_ms=float(_pick(
                parsed_args, "drlRewardTimeScale", env,
                "MASTER_DRL_REWARD_TIME_SCALE_MS", 1000.0)),
            reward_clip=float(_pick(parsed_args, "drlRewardClip", env,
                                    "MASTER_DRL_REWARD_CLIP", 10.0)),
            # Objective repair. In "penalty" mode (the shipped default) the
            # shaping terms are priced inside the reward. In "constraint" mode
            # they leave the reward entirely and become a bound on the action
            # set, so the learned objective is the physical objective by
            # construction and the shaping term can no longer dominate it.
            reward_shaping_mode=str(_pick(
                parsed_args, "drlRewardShapingMode", env,
                "MASTER_DRL_REWARD_SHAPING_MODE", "penalty")).strip().lower(),
            reward_shaping_epsilon=float(_pick(
                parsed_args, "drlRewardShapingEpsilon", env,
                "MASTER_DRL_REWARD_SHAPING_EPSILON", 0.35)),
        )
        cfg.validate()
        return cfg

    def normalizes_advantages(self, algorithm: str | None = None) -> bool:
        """Whether ``algorithm`` normalises its advantage in this run.

        See :attr:`advantage_normalization`: ``auto`` reproduces the shipped
        per-algorithm behaviour (PPO/APPO normalise, the others do not), while
        ``on``/``off`` force the same treatment on every arm so an E4
        comparison measures the algorithms rather than the mismatch.
        """
        name = str(algorithm or self.algorithm).upper()
        if self.advantage_normalization == "on":
            return True
        if self.advantage_normalization == "off":
            return False
        return name in {"PPO", "APPO"}

    def validate(self) -> None:
        supported = {"DRL", "PPO", "A2C", "A3C", "DQN", "IMPALA", "APPO"}
        if self.algorithm not in supported:
            raise ValueError(
                f"Unsupported online DRL algorithm: {self.algorithm}. "
                f"Supported: {sorted(supported)}"
            )
        if self.algorithm == "DRL":
            self.algorithm = "PPO"
        if self.batch_episodes < 1:
            raise ValueError("batch_episodes must be >= 1")
        if self.learner_workers < 1:
            raise ValueError("learner_workers must be >= 1")
        if self.checkpoint_interval_updates < 1:
            raise ValueError("checkpoint_interval_updates must be >= 1")
        if self.feedback_samples_per_placement < 1:
            raise ValueError("feedback_samples_per_placement must be >= 1")
        if self.max_feedback_updates_per_placement < 0:
            raise ValueError(
                "max_feedback_updates_per_placement must be >= 0"
            )
        if self.action_temperature <= 0:
            raise ValueError("action_temperature must be > 0")
        if self.metric_grace_seconds < 0:
            raise ValueError("metric_grace_seconds must be >= 0")
        if self.advantage_normalization not in ADVANTAGE_NORMALIZATION_MODES:
            raise ValueError(
                "advantage_normalization must be one of "
                f"{sorted(ADVANTAGE_NORMALIZATION_MODES)}, got "
                f"{self.advantage_normalization!r}"
            )

        if self.twin_model_members < 2:
            raise ValueError("twin_model_members must be >= 2")
        if not 0.0 < self.twin_bootstrap_probability <= 1.0:
            raise ValueError("twin_bootstrap_probability must be in (0, 1]")
        if not 0.0 < self.twin_calibration_rate <= 1.0:
            raise ValueError("twin_calibration_rate must be in (0, 1]")
        if not 0.0 < self.twin_error_ema_rate <= 1.0:
            raise ValueError("twin_error_ema_rate must be in (0, 1]")
        if self.twin_warmup_real_episodes < 1:
            raise ValueError("twin_warmup_real_episodes must be >= 1")
        if not 0.0 <= self.twin_min_confidence <= 1.0:
            raise ValueError("twin_min_confidence must be in [0, 1]")
        if self.twin_min_rollouts_per_real < 0:
            raise ValueError("twin_min_rollouts_per_real must be >= 0")
        if self.twin_max_rollouts_per_real < self.twin_min_rollouts_per_real:
            raise ValueError(
                "twin_max_rollouts_per_real must be >= twin_min_rollouts_per_real"
            )
        if not 0.0 <= self.twin_max_rollout_uncertainty <= 1.0:
            raise ValueError("twin_max_rollout_uncertainty must be in [0, 1]")
        if not 0.0 <= self.twin_min_sample_weight <= self.twin_max_sample_weight:
            raise ValueError("Twin sample weights are invalid")
        if self.twin_max_total_weight_per_real <= 0.0:
            raise ValueError("twin_max_total_weight_per_real must be > 0")
        if self.twin_max_policy_lag < 0:
            raise ValueError("twin_max_policy_lag must be >= 0")
        if self.twin_state_save_interval < 1:
            raise ValueError("twin_state_save_interval must be >= 1")

        if self.reward_time_scale_ms <= 0:
            raise ValueError("reward_time_scale_ms must be > 0")
        if self.reward_shaping_mode not in {"penalty", "constraint"}:
            raise ValueError(
                "reward_shaping_mode must be 'penalty' or 'constraint', got "
                f"{self.reward_shaping_mode!r}"
            )
        if self.reward_shaping_epsilon < 0:
            raise ValueError("reward_shaping_epsilon must be >= 0")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
