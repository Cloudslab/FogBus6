from types import SimpleNamespace

import pytest
from sec_conec_drl.config import OnlineDRLConfig
from sec_conec_drl.features import PlacementFeatureBuilder
from sec_conec_drl.runtime import OnlineLearningRuntime
from sec_conec_drl.types import (
    CompletedTrajectory,
    PlacementEpisode,
    PolicyStep,
)
from sec_conec_twin.manager import DigitalTwinManager
from sec_conec_twin.simulator import TwinSchedulingEnvironment


def _task(name, parents=(), children=()):
    return SimpleNamespace(
        name=name,
        parents=[SimpleNamespace(name=item) for item in parents],
        children=[SimpleNamespace(name=item) for item in children],
    )


def _actor(host_id, cpu=0.1, memory=0.1):
    resources = SimpleNamespace(
        cpu=SimpleNamespace(cores=4, frequency=2400.0, utilization=cpu),
        memory=SimpleNamespace(maximum=8 * 1024**3, utilization=memory),
        images=set(),
        runningContainers=set(),
    )
    return SimpleNamespace(
        hostID=host_id,
        name=host_id,
        nameConsistent=host_id,
        actorResources=resources,
    )


def _builder(config):
    first = _task("first", children=("second",))
    second = _task("second", parents=("first",))
    application = SimpleNamespace(
        nameWithLabel="twin-app",
        tasksWithDependency={"first": first, "second": second},
        entryTasks=[first],
    )
    user = SimpleNamespace(application=application)
    return PlacementFeatureBuilder(
        user=user,
        actors=[_actor("host-a"), _actor("host-b", cpu=0.3)],
        system_performance=SimpleNamespace(latency={}, processingTime={}),
        is_container_mode=False,
        config=config,
    )


def test_twin_environment_reuses_real_observation_contract(tmp_path):
    config = OnlineDRLConfig(
        checkpoint_path=str(tmp_path / "ppo.pt"),
        metrics_log_path=str(tmp_path / "training.jsonl"),
        twin_state_path=str(tmp_path / "twin.json"),
        twin_metrics_log_path=str(tmp_path / "twin.jsonl"),
        auto_resume=False,
        twin_auto_resume=False,
    )
    runtime = OnlineLearningRuntime(config)
    manager = DigitalTwinManager(config, runtime)
    builder = _builder(config)
    scenario = builder.export_twin_scenario()
    environment = TwinSchedulingEnvironment(
        scenario, manager.calibrator, config
    )
    observation = environment.observe()
    assert len(observation.actor_features) == 2
    assert len(observation.actor_features[0]) == 12
    assert observation.action_mask == [True, True]
    environment.apply(0)
    environment.apply(1)
    prediction = environment.simulate()
    assert prediction.metrics["response_time_ms"] > 0
    assert prediction.metrics["cross_actor_edges"] == 1.0
    manager.close()
    runtime.close()


def test_real_execution_generates_weighted_twin_rollouts(tmp_path):
    config = OnlineDRLConfig(
        algorithm="PPO",
        checkpoint_path=str(tmp_path / "ppo.pt"),
        metrics_log_path=str(tmp_path / "training.jsonl"),
        twin_state_path=str(tmp_path / "twin.json"),
        twin_metrics_log_path=str(tmp_path / "twin.jsonl"),
        auto_resume=False,
        twin_auto_resume=False,
        twin_enabled=True,
        twin_warmup_real_episodes=1,
        twin_min_confidence=0.0,
        twin_min_rollouts_per_real=2,
        twin_max_rollouts_per_real=2,
        twin_max_rollout_uncertainty=1.0,
        batch_episodes=1,
        update_epochs=1,
        max_batch_wait_seconds=0.1,
    )
    runtime = OnlineLearningRuntime(config)
    manager = DigitalTwinManager(config, runtime)
    builder = _builder(config)
    steps = []
    while not builder.done:
        task_name = builder.current_task_name
        observation = builder.observe()
        action = runtime.act(observation)
        steps.append(PolicyStep(
            task_name=task_name,
            original_task_index=builder.task_original_index(task_name),
            observation=observation,
            action=action.action,
            behavior_log_prob=action.log_prob,
            behavior_value=action.value,
            policy_version=action.policy_version,
            heuristic_weight=runtime.heuristic_weight(),
        ))
        builder.apply(action.action)
    episode = PlacementEpisode(
        episode_id="real-placement",
        user_id="user",
        application_name="twin-app",
        algorithm="PPO",
        steps=steps,
        actor_host_ids=["host-a", "host-b"],
        assignments=builder.assignments_in_original_order(),
        task_dependencies={"first": [], "second": ["first"]},
        task_order=["first", "second"],
        twin_scenario=builder.export_twin_scenario(),
    )
    task_metrics = []
    for task_name, actor_index in zip(
        episode.task_order, episode.assignments, strict=True
    ):
        task_metrics.append({
            "taskName": task_name,
            "actorHostID": episode.actor_host_ids[actor_index],
            "executionMs": 10.0 + actor_index,
            "processingMs": 10.0 + actor_index,
            "outputBytes": 128,
        })
    trajectory = CompletedTrajectory(
        episode_id="real-placement:1",
        user_id="user",
        application_name="twin-app",
        algorithm="PPO",
        steps=steps,
        reward=0.5,
        metrics={
            "success": True,
            "response_time_ms": 30.0,
            "processing_time_ms": 21.0,
            "critical_processing_time_ms": 21.0,
            "network_wait_ms": 9.0,
            "load_imbalance": 0.0,
            "placement_imbalance": 0.0,
            "overload_ratio": 0.0,
            "input_bytes": 64,
            "output_bytes": 128,
            "task_metrics": task_metrics,
        },
    )
    manager.process_real(episode, trajectory)
    assert manager.wait_until_idle(timeout=5.0)
    assert runtime.wait_until_idle(timeout=5.0)
    assert manager.calibrator.real_episodes == 1
    assert manager.generated_twin_trajectories == 2
    assert runtime.completed_episodes == 1
    assert runtime.completed_twin_episodes == 2
    assert runtime.update_count >= 1
    assert (tmp_path / "twin.json").exists()
    assert (tmp_path / "twin.jsonl").exists()
    manager.close()
    runtime.close()


def test_repeated_real_feedback_reduces_twin_prediction_error(tmp_path):
    from sec_conec_drl.types import CompletedTrajectory, PlacementEpisode
    from sec_conec_twin.calibrator import TwinCalibrator
    from sec_conec_twin.simulator import simulate_fixed_placement

    config = OnlineDRLConfig(
        twin_state_path=str(tmp_path / "calibration.json"),
        twin_auto_resume=False,
        twin_warmup_real_episodes=1,
        twin_min_confidence=0.0,
        twin_bootstrap_probability=1.0,
        twin_calibration_rate=0.5,
    )
    builder = _builder(config)
    scenario = builder.export_twin_scenario()
    calibrator = TwinCalibrator(
        config, tmp_path / "calibration.json"
    )
    assignments = [0, 0]
    observation = builder.observe()
    steps = [
        PolicyStep(
            task_name=name,
            original_task_index=index,
            observation=observation,
            action=0,
            behavior_log_prob=0.0,
            behavior_value=0.0,
            policy_version=0,
            heuristic_weight=1.0,
        )
        for index, name in enumerate(["first", "second"])
    ]
    episode = PlacementEpisode(
        episode_id="calibration",
        user_id="user",
        application_name="twin-app",
        algorithm="PPO",
        steps=steps,
        actor_host_ids=["host-a", "host-b"],
        assignments=assignments,
        task_dependencies={"first": [], "second": ["first"]},
        task_order=["first", "second"],
        twin_scenario=scenario,
    )
    metrics = {
        "success": True,
        "response_time_ms": 30.0,
        "processing_time_ms": 20.0,
        "critical_processing_time_ms": 20.0,
        "network_wait_ms": 10.0,
        "load_imbalance": 1.0,
        "placement_imbalance": 1.0,
        "overload_ratio": 0.0,
        "input_bytes": 64,
        "output_bytes": 128,
        "task_metrics": [
            {
                "taskName": "first",
                "actorHostID": "host-a",
                "executionMs": 10.0,
                "outputBytes": 128,
            },
            {
                "taskName": "second",
                "actorHostID": "host-a",
                "executionMs": 10.0,
                "outputBytes": 128,
            },
        ],
    }
    before = simulate_fixed_placement(
        scenario, calibrator, config, assignments
    ).metrics["response_time_ms"]
    for index in range(5):
        prediction = simulate_fixed_placement(
            scenario, calibrator, config, assignments
        )
        calibrator.observe_real(
            episode,
            CompletedTrajectory(
                episode_id=f"real-{index}",
                user_id="user",
                application_name="twin-app",
                algorithm="PPO",
                steps=steps,
                reward=0.0,
                metrics=metrics,
            ),
            prediction.metrics,
        )
    after = simulate_fixed_placement(
        scenario, calibrator, config, assignments
    ).metrics["response_time_ms"]
    assert abs(30.0 - after) < abs(30.0 - before)


@pytest.mark.parametrize(
    "algorithm",
    ["PPO", "A2C", "A3C", "DQN", "IMPALA", "APPO"],
)
def test_all_online_algorithms_accept_twin_augmented_batches(
    tmp_path, algorithm
):
    config = OnlineDRLConfig(
        algorithm=algorithm,
        checkpoint_path=str(tmp_path / f"{algorithm.lower()}.pt"),
        metrics_log_path=str(tmp_path / "training.jsonl"),
        twin_state_path=str(tmp_path / "twin.json"),
        twin_metrics_log_path=str(tmp_path / "twin.jsonl"),
        auto_resume=False,
        twin_auto_resume=False,
        twin_enabled=True,
        twin_warmup_real_episodes=1,
        twin_min_confidence=0.0,
        twin_min_rollouts_per_real=1,
        twin_max_rollouts_per_real=1,
        twin_max_rollout_uncertainty=1.0,
        batch_episodes=1,
        update_epochs=1,
        max_batch_wait_seconds=0.1,
        replay_batch_size=1,
    )
    runtime = OnlineLearningRuntime(config)
    manager = DigitalTwinManager(config, runtime)
    builder = _builder(config)
    steps = []
    while not builder.done:
        task_name = builder.current_task_name
        observation = builder.observe()
        action = runtime.act(observation)
        steps.append(PolicyStep(
            task_name=task_name,
            original_task_index=builder.task_original_index(task_name),
            observation=observation,
            action=action.action,
            behavior_log_prob=action.log_prob,
            behavior_value=action.value,
            policy_version=action.policy_version,
            heuristic_weight=runtime.heuristic_weight(),
        ))
        builder.apply(action.action)
    episode = PlacementEpisode(
        episode_id=f"{algorithm.lower()}-placement",
        user_id="user",
        application_name="twin-app",
        algorithm=algorithm,
        steps=steps,
        actor_host_ids=["host-a", "host-b"],
        assignments=builder.assignments_in_original_order(),
        task_dependencies={"first": [], "second": ["first"]},
        task_order=["first", "second"],
        twin_scenario=builder.export_twin_scenario(),
    )
    task_metrics = [
        {
            "taskName": task_name,
            "actorHostID": episode.actor_host_ids[actor_index],
            "executionMs": 10.0,
            "processingMs": 10.0,
            "outputBytes": 128,
        }
        for task_name, actor_index in zip(
            episode.task_order, episode.assignments, strict=True
        )
    ]
    trajectory = CompletedTrajectory(
        episode_id=f"{algorithm.lower()}-placement:1",
        user_id="user",
        application_name="twin-app",
        algorithm=algorithm,
        steps=steps,
        reward=0.5,
        metrics={
            "success": True,
            "response_time_ms": 30.0,
            "processing_time_ms": 20.0,
            "critical_processing_time_ms": 20.0,
            "network_wait_ms": 10.0,
            "load_imbalance": 0.0,
            "placement_imbalance": 0.0,
            "overload_ratio": 0.0,
            "input_bytes": 64,
            "output_bytes": 128,
            "task_metrics": task_metrics,
        },
    )
    manager.process_real(episode, trajectory)
    assert manager.wait_until_idle(timeout=10.0)
    assert runtime.wait_until_idle(timeout=10.0)
    assert runtime.completed_episodes == 1
    assert runtime.completed_twin_episodes == 1
    assert runtime.update_count >= 1
    manager.close()
    runtime.close()
