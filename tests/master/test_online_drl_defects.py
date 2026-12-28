"""Regression tests for SecConEC online-DRL runtime invariants.

- The twin mirror enforces the identical repaired-objective constraint bound as
  the live feature builder.
- A partial episode finalised after the grace window is recorded as a failure
  rather than a reward computed from incomplete metrics.
- Advantage normalisation is an explicit, documented option across PPO, APPO,
  A2C, A3C, and IMPALA.
- Request failures are recorded as explicit failure records rather than
  synthesising timeout latencies into measured fields.
"""

from __future__ import annotations

import json
import time
from types import SimpleNamespace

import pytest
from sec_conec_drl.config import OnlineDRLConfig
from sec_conec_drl.features import PlacementFeatureBuilder
from sec_conec_drl.feedback import OnlineFeedbackManager
from sec_conec_drl.types import (
    CompletedTrajectory,
    Observation,
    PlacementEpisode,
    PolicyStep,
)
from sec_conec_twin.calibrator import TwinCalibrator
from sec_conec_twin.simulator import TwinSchedulingEnvironment


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _observation():
    return Observation(
        actor_features=[[0.2] * 12, [0.7] * 12],
        task_features=[0.1] * 10,
        global_features=[0.2] * 8,
        action_mask=[True, True],
        heuristic_logits=[1.0, 0.0],
    )


def _task(name, parents=(), children=()):
    return SimpleNamespace(
        name=name,
        parents=[SimpleNamespace(name=item) for item in parents],
        children=[SimpleNamespace(name=item) for item in children],
    )


def _actor(host_id, cpu=0.1, memory=0.1, cores=4, frequency=2400.0):
    resources = SimpleNamespace(
        cpu=SimpleNamespace(
            cores=cores, frequency=frequency, utilization=cpu),
        memory=SimpleNamespace(
            maximum=8 * 1024**3, utilization=memory),
        images=set(),
        runningContainers=set(),
    )
    return SimpleNamespace(
        hostID=host_id,
        name=host_id,
        nameConsistent=host_id,
        actorResources=resources,
    )


def _chain_application(length=4):
    tasks = {}
    previous = None
    for index in range(length):
        name = f"task-{index}"
        task = _task(
            name,
            parents=() if previous is None else (previous,),
            children=() if index == length - 1 else (f"task-{index + 1}",),
        )
        tasks[name] = task
        previous = name
    return SimpleNamespace(
        nameWithLabel="chain",
        tasksWithDependency=tasks,
        entryTasks=[tasks["task-0"]],
    )


def _constraint_builder(epsilon: float = 1.0, actors=None):
    application = _chain_application()
    user = SimpleNamespace(application=application)
    config = OnlineDRLConfig(
        reward_shaping_mode="constraint",
        reward_shaping_epsilon=epsilon,
    )
    builder = PlacementFeatureBuilder(
        user=user,
        actors=actors or [_actor("a"), _actor("b"), _actor("c")],
        system_performance=SimpleNamespace(latency={}, processingTime={}),
        is_container_mode=False,
        config=config,
    )
    return builder, config


# --------------------------------------------------------------------------- #
# The twin mirror enforces the same repaired-objective bound
# --------------------------------------------------------------------------- #
def test_twin_mirror_masks_the_same_forbidden_actions_as_the_real_builder(
    tmp_path,
):
    builder, config = _constraint_builder(epsilon=1.0)
    scenario = builder.export_twin_scenario()
    calibrator = TwinCalibrator(config, tmp_path / "twin-state.json")
    environment = TwinSchedulingEnvironment(scenario, calibrator, config)

    saw_blocked_action = False
    while not builder.done:
        real = builder.observe()
        mirrored = environment.observe()
        assert mirrored.action_mask == real.action_mask, (
            "the twin mirror must advertise the same action set as the live "
            "builder; a constraint-mode run must not generate virtual "
            "experience over actions the deployed bound forbids"
        )
        if not all(real.action_mask):
            saw_blocked_action = True
        action = next(
            index for index, valid in enumerate(real.action_mask) if valid)
        builder.apply(action)
        environment.apply(action)
    assert saw_blocked_action, (
        "the fixture must make the bound bind, or this test proves nothing")
    # Disclosure counters mirror too, so the twin trajectory can be compared
    # with the real episode it augments.
    assert environment.constraint_blocks == builder.constraint_blocks
    assert environment.constraint_yield_steps == builder.constraint_yield_steps


def test_twin_apply_refuses_a_masked_actor(tmp_path):
    builder, config = _constraint_builder(epsilon=1.0)
    scenario = builder.export_twin_scenario()
    calibrator = TwinCalibrator(config, tmp_path / "twin-state.json")
    environment = TwinSchedulingEnvironment(scenario, calibrator, config)

    # Step 0's bound excludes every actor (the step yields), so the first
    # placement goes to actor 0 under the unbounded fallback.
    first = builder.observe()
    action = next(
        index for index, valid in enumerate(first.action_mask) if valid)
    builder.apply(action)
    environment.apply(action)

    real = builder.observe()
    if all(real.action_mask):
        pytest.skip("fixture did not produce a masked step")
    forbidden = next(
        index for index, valid in enumerate(real.action_mask) if not valid)
    assert environment.observe().action_mask[forbidden] is False
    with pytest.raises(ValueError):
        environment.apply(forbidden)


def test_penalty_mode_still_ignores_the_bound(tmp_path):
    """The bound belongs to the repaired objective; penalty mode is unchanged."""
    builder, config = _constraint_builder(epsilon=1.0)
    config.reward_shaping_mode = "penalty"
    scenario = builder.export_twin_scenario()
    calibrator = TwinCalibrator(config, tmp_path / "twin-state.json")
    environment = TwinSchedulingEnvironment(scenario, calibrator, config)
    while not builder.done:
        real = builder.observe()
        mirrored = environment.observe()
        assert mirrored.action_mask == real.action_mask == [True, True, True]
        builder.apply(0)
        environment.apply(0)
    assert environment.constraint_blocks == 0


# --------------------------------------------------------------------------- #
# Advantage normalisation is an explicit, documented option
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "setting, expected",
    [
        ("auto", {"PPO": True, "APPO": True, "A2C": False,
                  "A3C": False, "IMPALA": False}),
        ("on", {"PPO": True, "APPO": True, "A2C": True,
                "A3C": True, "IMPALA": True}),
        ("off", {"PPO": False, "APPO": False, "A2C": False,
                 "A3C": False, "IMPALA": False}),
    ],
)
def test_advantage_normalisation_matrix(setting, expected):
    config = OnlineDRLConfig(advantage_normalization=setting)
    config.validate()
    for algorithm, normalises in expected.items():
        assert config.normalizes_advantages(algorithm) is normalises


def test_advantage_normalisation_parses_strictly():
    from sec_conec_drl.config import _as_advantage_normalization

    assert _as_advantage_normalization(None) == "auto"
    assert _as_advantage_normalization("") == "auto"
    assert _as_advantage_normalization(True) == "on"
    assert _as_advantage_normalization(False) == "off"
    assert _as_advantage_normalization(" TRUE ") == "on"
    assert _as_advantage_normalization("off") == "off"
    with pytest.raises(ValueError):
        _as_advantage_normalization("sometimes")

    config = OnlineDRLConfig(advantage_normalization="sometimes")
    with pytest.raises(ValueError):
        config.validate()


def _trajectory_for(learner, reward=8.0):
    observation = _observation()
    steps = []
    for index in range(2):
        action = learner.act(
            observation,
            heuristic_weight=1.0,
            policy_version=0,
            completed_episodes=0,
            deterministic=False,
        )
        steps.append(PolicyStep(
            task_name=f"task-{index}",
            original_task_index=index,
            observation=observation,
            action=action.action,
            behavior_log_prob=action.log_prob,
            behavior_value=action.value,
            policy_version=0,
            heuristic_weight=1.0,
        ))
    return CompletedTrajectory(
        episode_id="episode",
        user_id="user",
        application_name="app",
        algorithm=learner.config.algorithm,
        steps=steps,
        reward=reward,
        metrics={},
    )


def _update_with(algorithm: str, setting: str):
    from sec_conec_drl.algorithms import create_algorithm

    reference = create_algorithm(OnlineDRLConfig(algorithm="PPO"))
    trajectory = _trajectory_for(reference)
    config = OnlineDRLConfig(
        algorithm=algorithm,
        advantage_normalization=setting,
        update_epochs=1,
        batch_episodes=1,
    )
    config.validate()
    learner = create_algorithm(config)
    learner.load_model_state_dict(reference.model_state_dict())
    return learner.update([trajectory], current_policy_version=0)


def test_ppo_auto_matches_on_and_differs_from_off():
    """``auto`` keeps PPO's shipped normalisation; ``off`` is the raw arm."""
    auto = _update_with("PPO", "auto")
    on = _update_with("PPO", "on")
    off = _update_with("PPO", "off")
    assert auto["policy_loss"] == pytest.approx(on["policy_loss"])
    assert off["policy_loss"] != pytest.approx(on["policy_loss"], rel=1e-6)


def test_a2c_auto_matches_off_and_on_normalises():
    """A2C's shipped behaviour is raw; ``on`` adds the normalisation."""
    auto = _update_with("A2C", "auto")
    off = _update_with("A2C", "off")
    on = _update_with("A2C", "on")
    assert auto["policy_loss"] == pytest.approx(off["policy_loss"])
    assert on["policy_loss"] != pytest.approx(off["policy_loss"], rel=1e-6)


def test_impala_honours_the_option():
    auto = _update_with("IMPALA", "auto")
    on = _update_with("IMPALA", "on")
    assert auto["updated"] == 1.0
    assert on["updated"] == 1.0
    assert auto["policy_loss"] != pytest.approx(on["policy_loss"], rel=1e-6)


# --------------------------------------------------------------------------- #
# A partial episode is a failure, not a half-measured reward
# --------------------------------------------------------------------------- #
class _User:
    componentID = "user-1"


class _SubmittedRuntime:
    def __init__(self):
        self.policy_version = 0
        self.items = []

    def submit(self, trajectory):
        self.items.append(trajectory)


def _episode(task_count=3):
    observation = _observation()
    steps = [
        PolicyStep(
            task_name=f"task-{index}",
            original_task_index=index,
            observation=observation,
            action=0,
            behavior_log_prob=-0.1,
            behavior_value=0.0,
            policy_version=0,
            heuristic_weight=1.0,
        )
        for index in range(task_count)
    ]
    return PlacementEpisode(
        episode_id="episode",
        user_id="user-1",
        application_name="app",
        algorithm="PPO",
        steps=steps,
        actor_host_ids=["actor-a"],
        assignments=[0] * task_count,
        task_dependencies={step.task_name: [] for step in steps},
        task_order=[step.task_name for step in steps],
    )


def _wait_for(predicate, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


def test_partial_episode_is_recorded_as_a_failure(tmp_path):
    runtime = _SubmittedRuntime()
    config = OnlineDRLConfig(
        experience_log_path=str(tmp_path / "experience.jsonl"),
        metric_grace_seconds=0.01,
        feedback_samples_per_placement=1,
    )
    feedback = OnlineFeedbackManager(config, runtime)
    episode = _episode(task_count=3)
    feedback.register_episode(episode)

    data = {"sensoryData": {"value": 1}}
    request_id = feedback.start_request(_User(), data)
    feedback.record_task_metric({
        "requestID": request_id,
        "taskName": "task-0",
        "actorHostID": "actor-a",
        "processingMs": 4.0,
    })
    data["finalResult"] = 1
    assert feedback.finish_request(_User(), data, actor_snapshot=[]) is None

    assert _wait_for(lambda: bool(runtime.items)), (
        "the grace timer never ended the incomplete request")
    trajectory = runtime.items[0]
    metrics = trajectory.metrics
    assert metrics["success"] is False
    assert metrics["incomplete"] is True
    assert metrics["measured"] is False
    assert metrics["missing_task_metrics"] == 2
    # No metric-derived breakdown is invented from the one metric that arrived.
    assert metrics["processing_time_ms"] == 0.0
    assert metrics["critical_processing_time_ms"] == 0.0
    assert metrics["network_wait_ms"] == 0.0
    # The response time itself is measured (dispatch -> final result).
    assert metrics["response_time_ms"] >= 0.0
    # The failure penalty, not a reward computed from partial metrics.
    assert trajectory.reward < 0.0

    # A metric that arrives after the episode was finalised is not silently
    # folded into a completed episode.
    assert feedback.record_task_metric({
        "requestID": request_id,
        "taskName": "task-1",
        "actorHostID": "actor-a",
        "processingMs": 4.0,
    }) is None

    record = json.loads(
        (tmp_path / "experience.jsonl").read_text().splitlines()[0])
    assert record["metrics"]["incomplete"] is True


def test_complete_episode_still_finalises_with_full_metrics(tmp_path):
    runtime = _SubmittedRuntime()
    config = OnlineDRLConfig(
        experience_log_path=str(tmp_path / "experience.jsonl"),
        metric_grace_seconds=5.0,
    )
    feedback = OnlineFeedbackManager(config, runtime)
    episode = _episode(task_count=2)
    feedback.register_episode(episode)
    data = {"sensoryData": {"value": 1}}
    request_id = feedback.start_request(_User(), data)
    feedback.record_task_metric({
        "requestID": request_id, "taskName": "task-0",
        "actorHostID": "actor-a", "processingMs": 4.0,
    })
    data["finalResult"] = 1
    assert feedback.finish_request(_User(), data, actor_snapshot=[]) is None
    trajectory = feedback.record_task_metric({
        "requestID": request_id, "taskName": "task-1",
        "actorHostID": "actor-a", "processingMs": 4.0,
    })
    assert trajectory is runtime.items[0]
    assert trajectory.metrics["success"] is True
    assert "incomplete" in trajectory.metrics
    assert trajectory.metrics["incomplete"] is False
    assert trajectory.metrics["processing_time_ms"] == pytest.approx(8.0)


# --------------------------------------------------------------------------- #
# Failures are recorded as failures, never synthetic timeout measurements
# --------------------------------------------------------------------------- #
def test_failure_does_not_invent_a_600s_latency(tmp_path):
    runtime = _SubmittedRuntime()
    config = OnlineDRLConfig(
        experience_log_path=str(tmp_path / "experience.jsonl"),
        request_timeout_seconds=600.0,
    )
    feedback = OnlineFeedbackManager(config, runtime)
    episode = _episode(task_count=2)
    feedback.register_episode(episode)
    feedback.start_request(_User(), {"sensoryData": {"value": 1}})

    trajectory = feedback.fail_user("user-1", "user deregistered")
    assert trajectory is not None
    metrics = trajectory.metrics
    assert metrics["success"] is False
    assert metrics["failure"] is True
    assert metrics["measured"] is False
    assert metrics["failure_reason"] == "user deregistered"
    # The old code wrote request_timeout_seconds * 1000 into both fields.
    assert metrics["response_time_ms"] == 0.0
    assert metrics["network_wait_ms"] == 0.0
    assert trajectory.reward < 0.0
    assert runtime.items == [trajectory]

    record = json.loads(
        (tmp_path / "experience.jsonl").read_text().splitlines()[0])
    assert record["metrics"]["failure"] is True
    assert record["metrics"]["measured"] is False


def test_failure_after_a_learned_sample_is_recorded_not_dropped(tmp_path):
    runtime = _SubmittedRuntime()
    log = tmp_path / "experience.jsonl"
    config = OnlineDRLConfig(
        experience_log_path=str(log),
        metric_grace_seconds=0.01,
    )
    feedback = OnlineFeedbackManager(config, runtime)
    episode = _episode(task_count=1)
    feedback.register_episode(episode)
    data = {"sensoryData": {"value": 1}}
    request_id = feedback.start_request(_User(), data)
    feedback.record_task_metric({
        "requestID": request_id, "taskName": "task-0",
        "actorHostID": "actor-a", "processingMs": 4.0,
    })
    data["finalResult"] = 1
    assert feedback.finish_request(_User(), data, actor_snapshot=[]) is not None
    assert episode.feedback_updates == 1
    lines_before = len(log.read_text().splitlines())

    trajectory = feedback.fail_user("user-1", "terminated")
    assert trajectory is not None
    lines_after = len(log.read_text().splitlines())
    assert lines_after == lines_before + 1, (
        "a failure that follows a learned sample must still be recorded")
    # ... but the episode's steps are not used for a second training sample.
    assert runtime.items == [runtime.items[0]]
    assert len(runtime.items) == 1


def test_expired_requests_are_recorded_as_failures(tmp_path):
    runtime = _SubmittedRuntime()
    log = tmp_path / "experience.jsonl"
    config = OnlineDRLConfig(
        experience_log_path=str(log),
        request_timeout_seconds=10.0,
    )
    feedback = OnlineFeedbackManager(config, runtime)
    episode = _episode(task_count=1)
    feedback.register_episode(episode)
    request_id = feedback.start_request(_User(), {"sensoryData": {}})
    assert request_id in feedback.requests
    feedback.requests[request_id]["dispatch_ms"] -= 20_000.0
    # The next dispatch sweeps expired requests; it used to drop them silently.
    feedback.start_request(_User(), {"sensoryData": {}})
    assert request_id not in feedback.requests
    assert _wait_for(lambda: bool(runtime.items))
    metrics = runtime.items[0].metrics
    assert metrics["success"] is False
    assert metrics["incomplete"] is True
    assert metrics["failure"] is True
