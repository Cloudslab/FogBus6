from types import SimpleNamespace

import pytest
from sec_conec_drl.algorithms import create_algorithm
from sec_conec_drl.config import OnlineDRLConfig
from sec_conec_drl.features import PlacementFeatureBuilder
from sec_conec_drl.feedback import OnlineFeedbackManager
from sec_conec_drl.types import (
    CompletedTrajectory,
    Observation,
    PlacementEpisode,
    PolicyStep,
)


def _observation():
    return Observation(
        actor_features=[[0.2] * 12, [0.7] * 12],
        task_features=[0.1] * 10,
        global_features=[0.2] * 8,
        action_mask=[True, True],
        heuristic_logits=[1.0, 0.0],
    )


@pytest.mark.parametrize(
    "algorithm", ["PPO", "A2C", "A3C", "DQN", "IMPALA", "APPO"]
)
def test_algorithms_start_without_checkpoint_and_learn(algorithm, tmp_path):
    config = OnlineDRLConfig(
        algorithm=algorithm,
        checkpoint_path=str(tmp_path / f"{algorithm}.pt"),
        update_epochs=1,
        replay_batch_size=2,
        batch_episodes=1,
    )
    config.validate()
    learner = create_algorithm(config)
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
            policy_version=action.policy_version,
            heuristic_weight=1.0,
        ))
    trajectory = CompletedTrajectory(
        episode_id="episode",
        user_id="user",
        application_name="app",
        algorithm=algorithm,
        steps=steps,
        reward=1.0,
        metrics={"response_time_ms": 10.0},
    )
    metrics = learner.update([trajectory], current_policy_version=0)
    assert metrics["updated"] == 1.0


def _task(name, parents=(), children=()):
    return SimpleNamespace(
        name=name,
        parents=[SimpleNamespace(name=item) for item in parents],
        children=[SimpleNamespace(name=item) for item in children],
    )


def _actor(host_id, cpu=0.1, memory=0.1):
    resources = SimpleNamespace(
        cpu=SimpleNamespace(
            cores=4,
            frequency=2400.0,
            utilization=cpu,
        ),
        memory=SimpleNamespace(
            maximum=8 * 1024**3,
            utilization=memory,
        ),
        images=set(),
        runningContainers=set(),
    )
    return SimpleNamespace(
        hostID=host_id,
        name=host_id,
        nameConsistent=host_id,
        actorResources=resources,
    )


def test_feature_builder_uses_dag_and_variable_actor_count():
    first = _task("first", children=("second",))
    second = _task("second", parents=("first",))
    application = SimpleNamespace(
        tasksWithDependency={"first": first, "second": second},
        entryTasks=[first],
    )
    user = SimpleNamespace(application=application)
    builder = PlacementFeatureBuilder(
        user=user,
        actors=[_actor("a"), _actor("b", cpu=0.6), _actor("c")],
        system_performance=SimpleNamespace(latency={}, processingTime={}),
        is_container_mode=False,
        config=OnlineDRLConfig(),
    )
    first_observation = builder.observe()
    assert len(first_observation.actor_features) == 3
    assert first_observation.action_mask == [True, True, True]
    builder.apply(0)
    second_observation = builder.observe()
    assert second_observation.actor_features[0][9] == 1.0
    builder.apply(1)
    assert builder.assignments_in_original_order() == [0, 1]


class _SubmittedRuntime:
    def __init__(self):
        self.policy_version = 0
        self.items = []

    def submit(self, trajectory):
        self.items.append(trajectory)


class _User:
    componentID = "user-1"


def test_real_feedback_finishes_episode_and_submits_reward(tmp_path):
    runtime = _SubmittedRuntime()
    config = OnlineDRLConfig(
        experience_log_path=str(tmp_path / "experience.jsonl"),
        feedback_samples_per_placement=1,
        learn_every_result=False,
    )
    feedback = OnlineFeedbackManager(config, runtime)
    observation = _observation()
    step = PolicyStep(
        task_name="task",
        original_task_index=0,
        observation=observation,
        action=0,
        behavior_log_prob=-0.1,
        behavior_value=0.0,
        policy_version=0,
        heuristic_weight=1.0,
    )
    episode = PlacementEpisode(
        episode_id="episode-1",
        user_id="user-1",
        application_name="app",
        algorithm="PPO",
        steps=[step],
        actor_host_ids=["actor-a", "actor-b"],
        assignments=[0],
        task_dependencies={"task": []},
        task_order=["task"],
    )
    feedback.register_episode(episode)
    data = {"sensoryData": {"value": 1}}
    request_id = feedback.start_request(_User(), data)
    feedback.requests[request_id]["dispatch_ms"] -= 25.0
    feedback.record_task_metric({
        "requestID": request_id,
        "taskName": "task",
        "processingMs": 5.0,
    })
    result_data = {
        **data,
        "finalResult": 1,
    }
    feedback.finish_request(
        _User(),
        result_data,
        actor_snapshot=[{
            "cpu_utilization": 0.2,
            "memory_utilization": 0.3,
        }],
    )
    assert episode.finalized
    assert len(runtime.items) == 1
    assert runtime.items[0].metrics["task_metric_count"] == 1.0
    assert (tmp_path / "experience.jsonl").exists()


def test_master_factory_runs_online_ppo_and_updates_from_real_feedback(
    master_utils, tmp_path
):
    from sec_conec_policy.registry import get_scheduler
    from utils.master.application.base import Application
    from utils.master.application.task.dependency.base import TaskWithDependency
    from utils.master.logger.allSystemPerformance import AllSystemPerformance
    from utils.master.registry.roles.actor import Actor
    from utils.master.registry.roles.user import User
    from utils.types import CPU, ActorResources, Memory

    parsed = SimpleNamespace(
        drlCheckpoint=str(tmp_path / "online.pt"),
        drlBatchEpisodes=1,
        drlFeedbackSamples=1,
        drlCheckpointInterval=1,
        drlDevice="cpu",
        drlDeterministic=False,
    )
    basic = SimpleNamespace(
        debugLogger=SimpleNamespace(
            info=lambda *args, **kwargs: None,
            exception=lambda *args, **kwargs: None,
        )
    )
    scheduler = get_scheduler(
        "PPO",
        isContainerMode=False,
        basicComponent=basic,
        parsedArgs=parsed,
    )
    assert scheduler is not None
    first = TaskWithDependency("first")
    second = TaskWithDependency("second")
    first.children.add(second)
    second.parents.add(first)
    application = Application(
        "app",
        {"first": first, "second": second},
        [first],
    )
    user = User(application=application, componentID="u-online")
    actors = [
        Actor(
            hostID=f"host-{index}",
            componentID=f"actor-{index}",
            name=f"actor-{index}",
            nameConsistent=f"actor-{index}",
            actorResources=ActorResources(
                cpu=CPU(cores=4, frequency=2400.0, utilization=0.1),
                memory=Memory(maximum=8 * 1024**3, utilization=0.1),
            ),
        )
        for index in range(2)
    ]
    decision = scheduler._schedule(
        user=user,
        allActors=actors,
        systemPerformance=AllSystemPerformance(),
    )
    assert len(decision.indexSequence) == 2
    data = {"sensoryData": {"value": 1}}
    scheduler.on_request_started(user, data)
    request_id = data["_secconec_drl"]["request_id"]
    scheduler.on_task_metric({
        "requestID": request_id,
        "taskName": "first",
        "processingMs": 1.0,
    })
    scheduler.on_task_metric({
        "requestID": request_id,
        "taskName": "second",
        "processingMs": 1.0,
    })
    data["finalResult"] = 2
    scheduler.on_request_finished(user, data)
    assert scheduler.runtime.wait_until_idle(timeout=5.0)
    assert scheduler.runtime.completed_episodes == 1
    assert scheduler.runtime.update_count == 1
    scheduler.close()


def test_same_live_placement_keeps_learning_from_each_real_result(tmp_path):
    runtime = _SubmittedRuntime()
    config = OnlineDRLConfig(
        experience_log_path=str(tmp_path / "experience.jsonl"),
        feedback_samples_per_placement=1,
        learn_every_result=True,
    )
    feedback = OnlineFeedbackManager(config, runtime)
    observation = _observation()
    step = PolicyStep(
        task_name="task",
        original_task_index=0,
        observation=observation,
        action=0,
        behavior_log_prob=-0.1,
        behavior_value=0.0,
        policy_version=0,
        heuristic_weight=1.0,
    )
    episode = PlacementEpisode(
        episode_id="live-placement",
        user_id="user-1",
        application_name="app",
        algorithm="PPO",
        steps=[step],
        actor_host_ids=["actor-a"],
        assignments=[0],
        task_dependencies={"task": []},
        task_order=["task"],
    )
    feedback.register_episode(episode)
    for value in (1, 2):
        data = {"sensoryData": {"value": value}}
        request_id = feedback.start_request(_User(), data)
        feedback.record_task_metric({
            "requestID": request_id,
            "taskName": "task",
            "processingMs": 1.0,
        })
        data["finalResult"] = value
        feedback.finish_request(_User(), data, actor_snapshot=[])
    assert not episode.finalized
    assert episode.feedback_updates == 2
    assert len(runtime.items) == 2
    assert runtime.items[0].episode_id == "live-placement:1"
    assert runtime.items[1].episode_id == "live-placement:2"


def test_final_result_waits_for_late_task_metrics(tmp_path):
    runtime = _SubmittedRuntime()
    config = OnlineDRLConfig(
        experience_log_path=str(tmp_path / "experience.jsonl"),
        feedback_samples_per_placement=1,
        metric_grace_seconds=1.0,
    )
    feedback = OnlineFeedbackManager(config, runtime)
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
        for index in range(3)
    ]
    episode = PlacementEpisode(
        episode_id="late-metrics",
        user_id="user-1",
        application_name="app",
        algorithm="PPO",
        steps=steps,
        actor_host_ids=["actor-a"],
        assignments=[0, 0, 0],
        task_dependencies={step.task_name: [] for step in steps},
        task_order=[step.task_name for step in steps],
    )
    feedback.register_episode(episode)
    data = {"sensoryData": {"value": 1}}
    request_id = feedback.start_request(_User(), data)
    feedback.record_task_metric({
        "requestID": request_id,
        "taskName": "task-0",
        "actorHostID": "actor-a",
        "processingMs": 1.0,
    })
    data["finalResult"] = 1
    assert feedback.finish_request(_User(), data, actor_snapshot=[]) is None
    assert runtime.items == []
    feedback.record_task_metric({
        "requestID": request_id,
        "taskName": "task-1",
        "actorHostID": "actor-a",
        "processingMs": 1.0,
    })
    assert runtime.items == []
    trajectory = feedback.record_task_metric({
        "requestID": request_id,
        "taskName": "task-2",
        "actorHostID": "actor-a",
        "processingMs": 1.0,
    })
    assert trajectory is runtime.items[0]
    assert trajectory.metrics["task_metric_count"] == 3.0
