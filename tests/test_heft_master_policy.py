"""Live HEFT scheduler policy: registration, masks, and heterogeneity.

The policy is exercised through the same mock boundaries as the Random and
RoundRobin tests: an application exposing ``taskNameList`` and its dependency
graph, and mock Actors carrying a tier, CPU profile, and optional active-task
load. The tests pin the three live requirements: ``HEFT`` resolves through the
master registry, residency masks are never crossed, and faster/unqueued hosts
are preferred while fork-join branches spread across fast Actors.
"""

from __future__ import annotations


class MockCPU:
    def __init__(
            self,
            cores=1.0,
            frequency=2400.0,
            utilization=0.0,
            total=None):
        self.cores = cores
        self.frequency = frequency
        self.utilization = utilization
        if total is not None:
            self.total = total


class MockResources:
    def __init__(self, cpu=None):
        self.cpu = cpu if cpu is not None else MockCPU()
        self.runningContainers = set()


class MockActor:
    def __init__(self, hostID, tier, cpu=None, runningTasks=None):
        self.hostID = hostID
        self.domainName = "d1"
        self.tier = tier
        self.actorResources = MockResources(cpu)
        if runningTasks is not None:
            self.runningTasks = list(runningTasks)


class MockTask:
    def __init__(self, name):
        self.name = name

    def __hash__(self):
        return hash(self.name)

    def __eq__(self, other):
        return getattr(other, "name", other) == self.name


class MockTaskWithDependency:
    def __init__(self, name):
        self.name = name
        self.parents = set()
        self.children = set()


class MockApplication:
    def __init__(self, tasks, edges=(), tierMask=None, stageTaskNames=()):
        self.taskNameList = list(tasks)
        self.label = ""
        self.tierMask = dict(tierMask or {})
        self.stageTaskNames = list(stageTaskNames)
        self.tasksWithDependency = {
            name: MockTaskWithDependency(name)
            for name in tasks
        }
        for parent, child in edges:
            self.tasksWithDependency[parent].children.add(MockTask(child))
            self.tasksWithDependency[child].parents.add(MockTask(parent))


class MockUser:
    name = "user-1"
    domainName = "d1"

    def __init__(self, application):
        self.application = application


def _serial_application():
    tasks = ["t0", "t1", "t2", "t3"]
    edges = [(tasks[i], tasks[i + 1]) for i in range(len(tasks) - 1)]
    return MockApplication(tasks, edges=edges)


def _fork_join_application(tierMask=None):
    # S08-shaped nine-task fork-join: gate splits into detect->nms and
    # scene_stats, both joining at track, then classify -> alert. Tasks 0..4
    # carry the camera class used by the residency mask.
    tasks = [f"camera{index}" for index in range(5)] + [
        f"alert{index}" for index in range(5, 9)
    ]
    edges = [
        (tasks[0], tasks[1]),
        (tasks[1], tasks[2]),
        (tasks[2], tasks[3]),
        (tasks[2], tasks[4]),
        (tasks[3], tasks[5]),
        (tasks[4], tasks[6]),
        (tasks[5], tasks[6]),
        (tasks[6], tasks[7]),
        (tasks[7], tasks[8]),
    ]
    return MockApplication(tasks, edges=edges, tierMask=tierMask)


def _policy(master_utils):
    from utils.master.scheduler.policies.schedulerHEFTPolicy import (
        SchedulerHEFTPolicy,
    )

    return SchedulerHEFTPolicy(isContainerMode=False)


def test_heft_is_registered_and_selectable(master_utils):
    from sec_conec_policy.builtin import register_builtin_schedulers
    from sec_conec_policy.registry import _SCHEDULERS, get_scheduler
    from utils.master.scheduler.tools.initSchedulerByName import (
        initSchedulerByName,
    )

    register_builtin_schedulers()
    assert "HEFT" in _SCHEDULERS

    scheduler = get_scheduler("HEFT", isContainerMode=False)
    assert scheduler is not None
    assert scheduler.name == "HEFT"

    factory_scheduler = initSchedulerByName(
        knownMasters=set(),
        minimumActors=1,
        schedulerName="HEFT",
        basicComponent=None,
        isContainerMode=False,
        parsedArgs=None,
    )
    assert factory_scheduler is not None
    assert factory_scheduler.name == "HEFT"


def test_serial_chain_decision_shape_and_fast_unqueued_host(master_utils):
    scheduler = _policy(master_utils)
    application = _serial_application()
    actors = [
        MockActor("edge0", "edge"),
        MockActor("fog0", "fog"),
        MockActor("cloud0", "cloud"),
        # Equally fast cloud host already carrying an active task.
        MockActor("cloud1", "cloud", runningTasks=["busy-task"]),
    ]

    decision = scheduler._schedule(
        user=MockUser(application), allActors=actors)

    assert len(decision.indexSequence) == len(application.taskNameList)
    assert decision.schedulingTime >= 0.0
    host_ids = {actor.hostID for actor in actors}
    for actor_index in decision.indexSequence:
        assert actor_index in decision.indexToHostID
        assert decision.indexToHostID[actor_index] in host_ids
        int(actor_index)
    for actor_index, host_id in decision.indexToHostID.items():
        assert actors[int(actor_index)].hostID == host_id

    # The fastest unqueued host wins the serial critical path.
    assert set(decision.indexSequence) == {"2"}
    assert decision.indexToHostID == {"2": "cloud0"}


def test_fork_join_mask_compliance(master_utils):
    scheduler = _policy(master_utils)
    mask = {
        "camera": ("edge", "fog"),
        "alert": ("edge", "fog", "cloud"),
    }
    application = _fork_join_application(tierMask=mask)
    actors = [
        MockActor("edge0", "edge"),
        MockActor("fog0", "fog"),
        MockActor("cloud0", "cloud"),
    ]

    decision = scheduler._schedule(
        user=MockUser(application), allActors=actors)

    assert len(decision.indexSequence) == len(application.taskNameList)
    for actor_index in decision.indexSequence:
        assert actor_index in decision.indexToHostID
        int(actor_index)
    for actor_index, host_id in decision.indexToHostID.items():
        assert actors[int(actor_index)].hostID == host_id

    for task_index, actor_index in enumerate(decision.indexSequence):
        if task_index < 5:
            actor = actors[int(actor_index)]
            assert actor.tier in {"edge", "fog"}
            assert actor_index != "2"  # never the cloud actor index


def test_fork_join_spreads_parallel_branches_across_fast_actors(master_utils):
    scheduler = _policy(master_utils)
    application = _fork_join_application(tierMask={})
    actors = [
        MockActor("edge0", "edge"),
        MockActor("fog0", "fog"),
        MockActor("cloud0", "cloud"),
        MockActor("cloud1", "cloud"),
    ]

    decision = scheduler._schedule(
        user=MockUser(application), allActors=actors)

    assert len(decision.indexSequence) == len(application.taskNameList)
    chosen_hosts = [
        decision.indexToHostID[actor_index]
        for actor_index in decision.indexSequence
    ]

    # The slow edge host never receives work while both fast cloud hosts are
    # free, and the parallel fork-join branch spreads onto the second fast host
    # instead of queueing all nine tasks behind one Actor.
    assert "edge0" not in chosen_hosts
    assert len(set(decision.indexSequence)) >= 2
    assert {"cloud0", "cloud1"} <= set(chosen_hosts)
