"""Estimator and weights tests for the master-estimator component.

``weights.py`` computes weighted scheduling scores from profiler CSVs; it
imports the framework's ``dependencies`` module, which is built into the
container image and is not present in the repo.  Those tests install a minimal
stub for that single external boundary and exercise the real classes.

``estimator.py`` estimates per-TaskExecutor cost (response time) from
``AllSystemPerformance`` metrics over the application DAG.  The tests build a
real ``Application`` graph (A -> B -> C -> Actuator) and real ``Component``/
``Actor`` objects, then assert on the exact numeric estimates produced by the
pure metric math.
"""

from __future__ import annotations

import io
import sys
import types as _types

import pytest

# ---------------------------------------------------------------------------
# weights.py: the `dependencies` module lives only inside the container image.
# ---------------------------------------------------------------------------


class _StubApplication:
    def __init__(self, name: str):
        self.name = name


class _StubTask:
    def __init__(self, name: str):
        self.name = name


def _install_dependencies_stub():
    """Provide the `dependencies` module weights.py imports at top level."""
    if "dependencies" in sys.modules:
        return
    dep = _types.ModuleType("dependencies")
    dep.Application = _StubApplication
    dep.Task = _StubTask
    dep.loadDependencies = lambda: ({}, {})
    sys.modules["dependencies"] = dep


@pytest.fixture(scope="module")
def weights():
    _install_dependencies_stub()
    import weights as w

    return w


def _edge_weight(weights, app=None, source="srcA", destination="dstB"):
    if app is None:
        app = _StubApplication("app1")
    return weights.EdgeWeight(
        app=app,
        resolution=1000,
        source=source,
        destination=destination,
        medianReceivedPackageSize=1.5,
        medianSentPackageSize=2.5,
        lowestReceivingSpeed=3.5,
        highestReceivingSpeed=4.5,
        lowestSendingSpeed=5.5,
        highestSendingSpeed=6.5,
    )


def _task_weight(weights, app=None, task=None):
    if app is None:
        app = _StubApplication("app1")
    if task is None:
        task = _StubTask("t1")
    return weights.TaskWeight(
        app=app,
        resolution=1000,
        task=task,
        medianProcessingTime=1.5,
        medianCalls=2.5,
        CPUFrequency=3.5,
    )


def test_weight_stores_app_and_resolution(weights):
    app = _StubApplication("app1")
    w = weights.Weight(app=app, resolution=500)
    assert w.app is app
    assert w.resolution == 500


def test_edge_weight_stores_all_fields(weights):
    app = _StubApplication("app1")
    ew = _edge_weight(weights, app=app)
    assert ew.app is app
    assert ew.resolution == 1000
    assert ew.source == "srcA"
    assert ew.destination == "dstB"
    assert ew.medianReceivedPackageSize == 1.5
    assert ew.medianSentPackageSize == 2.5
    assert ew.lowestReceivingSpeed == 3.5
    assert ew.highestReceivingSpeed == 4.5
    assert ew.lowestSendingSpeed == 5.5
    assert ew.highestSendingSpeed == 6.5


def test_edge_weight_lookup_by_app_source_dest(weights):
    ew1 = _edge_weight(weights, _StubApplication("app1"), "srcA", "dstB")
    ew2 = _edge_weight(weights, _StubApplication("app2"), "srcC", "dstD")
    lookup = weights.EdgeWeightLookup([ew1, ew2])

    assert lookup["app1"]["srcA"]["dstB"] is ew1
    assert lookup["app2"]["srcC"]["dstD"] is ew2
    # a missing app yields a nested defaultdict; an absent (app, source)
    # pair still yields a defaultdict without instantiating an EdgeWeight.
    missing = lookup["nope"]["nope"]
    assert isinstance(missing, __import__("collections").defaultdict)


def test_edge_weights_delegates_to_lookup(weights):
    ew1 = _edge_weight(weights)
    edgeWeights = weights.EdgeWeights([ew1])
    assert edgeWeights["app1"]["srcA"]["dstB"] is ew1


def test_edge_weights_iter_is_broken_iter_protocol(weights):
    # __iter__ calls next() directly on the bare list, which raises TypeError
    # (list is not an iterator); iter() therefore cannot yield elements.
    edgeWeights = weights.EdgeWeights([_edge_weight(weights)])
    with pytest.raises(TypeError):
        iter(edgeWeights)


def test_load_edge_weights_parses_profiler_csv(weights, monkeypatch):
    # resolution carries a single trailing unit char that the parser strips
    csvContent = (
        "app,resolution,source,destination,medianReceived,medianSent,"
        "lowestRecv,highestRecv,lowestSend,highestSend\n"
        "app1,1000s,srcA,dstB,1.5,2.5,3.5,4.5,5.5,6.5\n"
        "app2,500s,srcC,dstD,7.5,8.5,9.5,10.5,11.5,12.5\n"
    )
    monkeypatch.setattr(
        "builtins.open", lambda *a, **k: io.StringIO(csvContent)
    )

    apps = {"app1": _StubApplication("app1"), "app2": _StubApplication("app2")}
    edgeWeights = weights.loadEdgeWeights(apps)

    ew = edgeWeights["app1"]["srcA"]["dstB"]
    assert ew.app is apps["app1"]
    assert ew.resolution == 1000
    assert ew.medianReceivedPackageSize == 1.5
    assert ew.medianSentPackageSize == 2.5
    assert ew.lowestReceivingSpeed == 3.5
    assert ew.highestReceivingSpeed == 4.5
    assert ew.lowestSendingSpeed == 5.5
    assert ew.highestSendingSpeed == 6.5

    ew2 = edgeWeights["app2"]["srcC"]["dstD"]
    assert ew2.app is apps["app2"]
    assert ew2.resolution == 500
    assert ew2.medianSentPackageSize == 8.5


def test_task_weight_stores_all_fields(weights):
    app = _StubApplication("app1")
    task = _StubTask("t1")
    tw = weights.TaskWeight(
        app=app,
        resolution=1000,
        task=task,
        medianProcessingTime=1.5,
        medianCalls=2.5,
        CPUFrequency=3.5,
    )
    assert tw.app is app
    assert tw.resolution == 1000
    assert tw.task is task
    assert tw.medianProcessingTime == 1.5
    assert tw.medianCalls == 2.5
    assert tw.CPUFrequency == 3.5


def test_task_weight_lookup_by_app_and_task(weights):
    tw1 = _task_weight(weights, _StubApplication("app1"), _StubTask("t1"))
    tw2 = _task_weight(weights, _StubApplication("app2"), _StubTask("t2"))
    lookup = weights.TaskWeightLookup([tw1, tw2])

    assert lookup["app1"]["t1"] is tw1
    assert lookup["app2"]["t2"] is tw2
    # a missing app yields a defaultdict whose factory would instantiate an
    # EdgeWeight, so only probe one level down.
    assert isinstance(lookup["nope"], __import__("collections").defaultdict)


def test_task_weights_delegates_to_lookup(weights):
    tw1 = _task_weight(weights)
    taskWeights = weights.TaskWeights([tw1])
    assert taskWeights["app1"]["t1"] is tw1


def test_task_weights_iter_is_broken_iter_protocol(weights):
    taskWeights = weights.TaskWeights([_task_weight(weights)])
    with pytest.raises(TypeError):
        iter(taskWeights)


def test_load_task_weights_parses_profiler_csv(weights, monkeypatch):
    csvContent = (
        "app,resolution,task,medianProcessing,medianCalls,cpuFrequency\n"
        "app1,1000s,t1,1.5,2.5,3.5\n"
        "app1,1000s,t2,4.5,5.5,6.5\n"
    )
    monkeypatch.setattr(
        "builtins.open", lambda *a, **k: io.StringIO(csvContent)
    )

    tasks = {"t1": _StubTask("t1"), "t2": _StubTask("t2")}
    apps = {"app1": _StubApplication("app1")}
    taskWeights = weights.loadTaskWeights(tasks, apps)

    tw = taskWeights["app1"]["t1"]
    assert tw.task is tasks["t1"]
    assert tw.app is apps["app1"]
    assert tw.medianProcessingTime == 1.5
    assert tw.medianCalls == 2.5
    assert tw.CPUFrequency == 3.5

    tw2 = taskWeights["app1"]["t2"]
    assert tw2.task is tasks["t2"]
    assert tw2.medianProcessingTime == 4.5


# ---------------------------------------------------------------------------
# estimator.py: real DAG + real Component/Actor objects, pure metric math.
# ---------------------------------------------------------------------------


def _make_dag_application():
    from utils.master.application.base import Application
    from utils.master.application.task.dependency.base import TaskWithDependency

    a = TaskWithDependency("A")
    b = TaskWithDependency("B")
    c = TaskWithDependency("C")
    actuator = TaskWithDependency("Actuator")
    a.children = {b}
    b.parents = {a}
    b.children = {c}
    c.parents = {b}
    c.children = {actuator}
    actuator.parents = {c}
    return Application(
        name="app",
        tasksWithDependency={"A": a, "B": b, "C": c, "Actuator": actuator},
        entryTasks=[a],
    )


def _build(master_utils):
    from utils.master.logger.allSystemPerformance import AllSystemPerformance
    from utils.master.registry.roles import Actor, Master, User
    from utils.master.scheduler.estimator import Estimator
    from utils.types import CPU, ActorResources, ComponentRole

    app = _make_dag_application()
    master = Master(
        role=ComponentRole.MASTER,
        addr=("10.0.0.1", 5001),
        hostID="hm",
        name="master",
        nameLogPrinting="master-log",
        nameConsistent="master_hm",
        componentID="m1",
    )
    user = User(
        application=app,
        addr=("10.0.0.9", 5009),
        hostID="hu",
        name="user",
        nameConsistent="user_hu",
        componentID="u1",
    )
    actors = [
        Actor(
            addr=("10.0.0.11", 5011),
            hostID="h0",
            name="actor0",
            nameConsistent="actor_h0",
            componentID="a0",
            actorResources=ActorResources(cpu=CPU(cores=1, frequency=1000.0)),
        ),
        Actor(
            addr=("10.0.0.12", 5012),
            hostID="h1",
            name="actor1",
            nameConsistent="actor_h1",
            componentID="a1",
            actorResources=ActorResources(cpu=CPU(cores=2, frequency=2000.0)),
        ),
    ]
    sp = AllSystemPerformance()
    est = Estimator(
        user=user,
        master=master,
        allActors=actors,
        systemPerformance=sp,
        isContainerMode=False,
    )
    return est, user, master, actors, sp, app


def test_estimator_init_state(master_utils):
    est, user, master, actors, sp, app = _build(master_utils)

    assert est.taskList == ["A", "B", "C", "Actuator"]
    assert est.taskNameToIndex == {"A": 0, "B": 1, "C": 2, "Actuator": 3}
    assert est.baseCostForNormalizing is None
    for taskName in est.taskList:
        assert est.actorsByTaskName[taskName] == actors


def test_generate_task_name_to_index(master_utils):
    est, *_ = _build(master_utils)
    assert est.generateTaskNameToIndex() == {
        "A": 0,
        "B": 1,
        "C": 2,
        "Actuator": 3,
    }


def test_estimate_cost_default_metrics(master_utils):
    """Empty system performance => the explicit unprofiled-hop placeholders.

    Each hop is ``UNPROFILED_LATENCY_MS + UNPROFILED_TRANSMISSION_MS`` = 0.2 ms
    (not the old fabricated 10.1 ms from ``1 byte / 0.1 "bps"``), plus the
    computing fallback .1 where a task executor has no record:

    cost = entry(master->A: .2 + .1) + A->B (.2 + .1) + B->C (.2 + .1)
           + C->Actuator (.2, no dest actor) = 1.1
    """
    est, *_ = _build(master_utils)
    cost = est.estimateCost([0, 0, 0, 0, 0.5, 1.0])
    assert cost == pytest.approx(1.1)


def test_estimate_cost_with_performance_lookups(master_utils):
    """Populated delay/processingTime keys drive edgeCost/computingCost hits.

    entry = 1.0 + 10 = 11.0
    A->B  = 2.0 + 20 = 22.0 => 33.0
    B->C  = 3.0 + 30 = 33.0 => 66.0
    C->Actuator (destActor None) = 4.0 => 70.0
    """
    from utils.types import ProcessingTime

    est, user, master, actors, sp, app = _build(master_utils)
    individual = est.mapIndexSequenceToActorSequence([0, 0, 0, 0])
    teA, _ = est.convertTask(individual, app.tasksWithDependency["A"])
    teB, _ = est.convertTask(individual, app.tasksWithDependency["B"])
    teC, _ = est.convertTask(individual, app.tasksWithDependency["C"])

    sp.delay = {
        master.nameConsistent: {teA.nameConsistent: 1.0},
        teA.nameConsistent: {teB.nameConsistent: 2.0},
        teB.nameConsistent: {teC.nameConsistent: 3.0},
        teC.nameConsistent: {master.nameConsistent: 4.0},
    }
    sp.processingTime = {
        teA.nameConsistent: ProcessingTime(teA.name, processingTime=10),
        teB.nameConsistent: ProcessingTime(teB.name, processingTime=20),
        teC.nameConsistent: ProcessingTime(teC.name, processingTime=30),
    }

    assert est.estimateCost([0, 0, 0, 0, 0.5, 1.0]) == 70.0


def test_estimate_cost_leaf_task_without_children(master_utils):
    """A leaf task that is not the Actuator exits via the no-children branch."""
    from utils.master.application.base import Application
    from utils.master.application.task.dependency.base import TaskWithDependency
    from utils.master.logger.allSystemPerformance import AllSystemPerformance
    from utils.master.registry.roles import Actor, Master, User
    from utils.master.scheduler.estimator import Estimator
    from utils.types import CPU, ActorResources, ComponentRole

    a = TaskWithDependency("A")
    leaf = TaskWithDependency("Leaf")
    a.children = {leaf}
    leaf.parents = {a}
    app = Application(
        name="app2", tasksWithDependency={"A": a, "Leaf": leaf}, entryTasks=[a]
    )
    master = Master(
        role=ComponentRole.MASTER,
        addr=("10.0.0.1", 5001),
        hostID="hm",
        name="master",
        nameLogPrinting="master-log",
        componentID="m1",
    )
    user = User(
        application=app,
        addr=("10.0.0.9", 5009),
        hostID="hu",
        name="user",
        nameConsistent="user_hu",
        componentID="u1",
    )
    actors = [
        Actor(
            hostID="h0",
            name="a0",
            componentID="a0",
            actorResources=ActorResources(cpu=CPU(cores=1, frequency=1000.0)),
        ),
    ]
    est = Estimator(
        user=user,
        master=master,
        allActors=actors,
        systemPerformance=AllSystemPerformance(),
        isContainerMode=False,
    )

    # entry (.2 + .1) + A->Leaf (.2 + .1) = .6; Leaf appends via the
    # "no more tasks" branch since its name is not the Actuator
    assert est.estimateCost([0, 0, 0.5, 1.0]) == pytest.approx(0.6)


def test_entry_cost_and_convert_task_special_names(master_utils):
    from utils.master.application.task.base import Task

    est, user, master, actors, sp, app = _build(master_utils)
    individual = est.mapIndexSequenceToActorSequence([0, 0, 0, 0])

    entryCosts = est.entryCost(individual)
    assert len(entryCosts) == 1
    # unprofiled hop (.1 latency + .1 transmission) + computing fallback .1
    assert entryCosts[0] == pytest.approx(0.3)

    # Sensor/Actuator tasks map to the master component with no actor
    for special in ("Actuator", "Sensor"):
        comp, actor = est.convertTask(individual, Task(special))
        assert comp is master
        assert actor is None

    # a normal task produces a TaskExecutor component plus its actor
    te, actor = est.convertTask(individual, app.tasksWithDependency["A"])
    assert actor is actors[0]
    assert te.nameConsistent == "TaskExecutor-A-_h0"


def test_edge_cost_lookup_hit_and_fallback(master_utils):
    est, user, master, actors, sp, app = _build(master_utils)
    individual = est.mapIndexSequenceToActorSequence([0, 0, 0, 0])
    teA, _ = est.convertTask(individual, app.tasksWithDependency["A"])

    sp.delay = {master.nameConsistent: {teA.nameConsistent: 5.0}}
    assert est.edgeCost(master, teA) == 5.0

    # dest key missing => estimation fallback: the explicit unprofiled-hop
    # placeholders, .1 latency + .1 transmission (was the fabricated 10.1)
    sp.delay = {master.nameConsistent: {}}
    assert est.edgeCost(master, teA) == pytest.approx(0.2)

    # source key missing => estimation fallback
    sp.delay = {}
    assert est.edgeCost(master, teA) == pytest.approx(0.2)


def test_computing_cost_lookup_and_estimate_math(master_utils):
    from utils.types import CPU, ProcessingTime, Resources

    est, user, master, actors, sp, app = _build(master_utils)
    individual = est.mapIndexSequenceToActorSequence([0, 0, 0, 0])
    teA, a0 = est.convertTask(individual, app.tasksWithDependency["A"])

    # nameConsistent-keyed hit returns the recorded processing time directly
    sp.processingTime = {
        teA.nameConsistent: ProcessingTime(teA.name, processingTime=10)
    }
    assert est.computingCost(teA, a0) == 10

    # name-keyed hit goes through the workload/provisioned-capacity math:
    # workload = 10 * (2 cores * 500 MHz) = 10000
    # divider  = actor (1 core * 1000 MHz) = 1000 => 10.0
    sp.processingTime = {
        teA.name: ProcessingTime(
            teA.name,
            processingTime=10,
            resources=Resources(cpu=CPU(cores=2, frequency=500.0)),
        )
    }
    assert est.estimateComputingCost(teA, a0) == 10.0


def test_estimate_computing_cost_edge_cases(master_utils):
    from utils.types import CPU, ProcessingTime, Resources

    est, user, master, actors, sp, app = _build(master_utils)
    individual = est.mapIndexSequenceToActorSequence([0, 0, 0, 0])
    teA, a0 = est.convertTask(individual, app.tasksWithDependency["A"])

    # no recorded processing time => default .1
    assert est.estimateComputingCost(teA, a0) == 0.1

    # recorded capacity of 0 => default .1
    sp.processingTime = {
        teA.name: ProcessingTime(
            teA.name,
            processingTime=10,
            resources=Resources(cpu=CPU(cores=0, frequency=0.0)),
        )
    }
    assert est.estimateComputingCost(teA, a0) == 0.1

    # actor with 0 provisioned capacity => default .1
    from utils.master.registry.roles import Actor
    from utils.types import ActorResources

    zeroActor = Actor(
        hostID="hZ",
        name="actorZ",
        nameConsistent="actor_hZ",
        actorResources=ActorResources(cpu=CPU(cores=0, frequency=0.0)),
    )
    sp.processingTime = {
        teA.name: ProcessingTime(
            teA.name,
            processingTime=10,
            resources=Resources(cpu=CPU(cores=2, frequency=500.0)),
        )
    }
    assert est.estimateComputingCost(teA, zeroActor) == 0.1


def test_edge_metric_defaults_and_latency_round_trip(master_utils):
    from utils.master.scheduler.estimator.estimator import (
        UNPROFILED_LATENCY_MS,
        UNPROFILED_TRANSMISSION_MS,
    )

    est, user, master, actors, sp, app = _build(master_utils)
    a0, a1 = actors

    # empty performance => the explicit "not profiled" sentinels (0 = no
    # profile for rate/size) and the .1 ms latency placeholder
    assert est.edgeLatency(a0, a1) == UNPROFILED_LATENCY_MS == 0.1
    assert est.edgeDataRate(a0, a1) == 0.0
    assert est.edgePacketSize(a0, a1) == 0
    assert est.edgeTransmissionCost(a0, a1) == UNPROFILED_TRANSMISSION_MS
    assert est.estimateEdgeCost(a0, a1) == pytest.approx(0.2)
    assert est.unprofiledHops == 2

    # the lookups gate on the DEST host also being a top-level key, so a
    # one-sided entry falls back to "not profiled" in both directions
    sp.latency = {a0.hostID: {a1.hostID: 5.0}}
    assert est.edgeLatency(a0, a1) == 0.1  # dest not a top-level key
    assert est.edgeLatency(a1, a0) == 0.1  # source not a top-level key
    sp.dataRate = {a0.hostID: {a1.hostID: 2.0}}
    assert est.edgeDataRate(a0, a1) == 0.0
    sp.packetSize = {a0.hostID: {a1.hostID: 4}}
    assert est.edgePacketSize(a0, a1) == 0

    # full lookup path (both hostIDs present as top-level keys):
    # 1000 * 8 bits/byte * 4000 bytes / 2_000_000 bps = 16 ms
    sp.latency = {a0.hostID: {a1.hostID: 5.0}, a1.hostID: {a0.hostID: 3.0}}
    sp.dataRate = {
        a0.hostID: {a1.hostID: 2_000_000.0},
        a1.hostID: {a0.hostID: 1_000_000.0},
    }
    sp.packetSize = {a0.hostID: {a1.hostID: 4000}, a1.hostID: {a0.hostID: 1000}}
    assert est.edgeLatency(a0, a1) == 5.0
    assert est.edgeDataRate(a0, a1) == 2_000_000.0
    assert est.edgePacketSize(a0, a1) == 4000
    # bytes / (bits/s) is SECONDS, so the cost must be converted to ms
    assert est.edgeTransmissionCost(a0, a1) == pytest.approx(16.0)
    assert est.estimateEdgeCost(a0, a1) == pytest.approx(21.0)

    # latencyRoundTrip sums both directions
    assert est.latencyRoundTrip(a0, a1) == 8.0


def test_edge_transmission_cost_zero_guards(master_utils):
    est, user, master, actors, sp, app = _build(master_utils)
    a0, a1 = actors

    sp.packetSize = {a0.hostID: {a1.hostID: 0}, a1.hostID: {a0.hostID: 1}}
    sp.dataRate = {a0.hostID: {a1.hostID: 2.0}, a1.hostID: {a0.hostID: 1.0}}
    # a zero packet size is the "no profile" sentinel, not a cost
    assert est.edgeTransmissionCost(a0, a1) == 0.1
    assert est.unprofiledHops == 1

    sp.packetSize = {a0.hostID: {a1.hostID: 4}, a1.hostID: {a0.hostID: 1}}
    sp.dataRate = {a0.hostID: {a1.hostID: 0}, a1.hostID: {a0.hostID: 1.0}}
    assert est.edgeTransmissionCost(a0, a1) == 0.1


def test_source_to_dest_cost(master_utils):
    est, user, master, actors, sp, app = _build(master_utils)
    individual = est.mapIndexSequenceToActorSequence([0, 0, 0, 0])
    teA, a0 = est.convertTask(individual, app.tasksWithDependency["A"])

    # no destActor => bare edge cost (.1 latency + .1 transmission)
    assert est.sourceToDestCost(master, teA, None) == pytest.approx(0.2)
    # with destActor => edge cost + computing cost (.2 + .1)
    assert est.sourceToDestCost(master, teA, a0) == pytest.approx(0.3)


def test_filter_actors_container_mode_image_match(master_utils):
    from utils.master.logger.allSystemPerformance import AllSystemPerformance
    from utils.master.registry.roles import Actor, Master, User
    from utils.master.scheduler.estimator import Estimator
    from utils.types import ActorResources, ComponentRole

    app = _make_dag_application()
    master = Master(
        role=ComponentRole.MASTER,
        addr=("10.0.0.1", 5001),
        hostID="hm",
        name="master",
        nameLogPrinting="master-log",
        componentID="m1",
    )
    user = User(
        application=app,
        addr=("10.0.0.9", 5009),
        hostID="hu",
        name="user",
        nameConsistent="user_hu",
        componentID="u1",
    )
    actors = [
        Actor(
            hostID="h0",
            name="a0",
            componentID="a0",
            actorResources=ActorResources(images={"fogbus2-a:1.0"}),
        ),
        Actor(
            hostID="h1",
            name="a1",
            componentID="a1",
            actorResources=ActorResources(
                images={"cloudslab/fogbus2-a:1.0", "fogbus2-b:1.0"}
            ),
        ),
        Actor(
            hostID="h2",
            name="a2",
            componentID="a2",
            actorResources=ActorResources(
                images={"fogbus2-b:1.0", "fogbus2-c:1.0"}
            ),
        ),
        Actor(
            hostID="h3",
            name="a3",
            componentID="a3",
            actorResources=ActorResources(
                images={"fogbus2-c:1.0", "fogbus2-actuator:1.0"}
            ),
        ),
    ]
    est = Estimator(
        user=user,
        master=master,
        allActors=actors,
        systemPerformance=AllSystemPerformance(),
        isContainerMode=True,
    )

    # task 'A' matches the bare image or the cloudslab-prefixed variant
    assert {a.hostID for a in est.actorsByTaskName["A"]} == {"h0", "h1"}
    # task 'B' matches bare images carrying fogbus2-b on h1 and h2
    assert {a.hostID for a in est.actorsByTaskName["B"]} == {"h1", "h2"}
    # every task in the DAG, including the Actuator sink, needs an actor
    assert {a.hostID for a in est.actorsByTaskName["C"]} == {"h2", "h3"}
    assert {a.hostID for a in est.actorsByTaskName["Actuator"]} == {"h3"}


def test_filter_actors_no_available_image_raises(master_utils):
    from utils.master.logger.allSystemPerformance import AllSystemPerformance
    from utils.master.registry.roles import Actor, Master, User
    from utils.master.scheduler.estimator import Estimator
    from utils.types import ActorResources, ComponentRole

    app = _make_dag_application()
    master = Master(
        role=ComponentRole.MASTER,
        addr=("10.0.0.1", 5001),
        hostID="hm",
        name="master",
        nameLogPrinting="master-log",
        componentID="m1",
    )
    user = User(
        application=app,
        addr=("10.0.0.9", 5009),
        hostID="hu",
        name="user",
        nameConsistent="user_hu",
        componentID="u1",
    )
    actors = [
        Actor(
            hostID="h0",
            name="a0",
            componentID="a0",
            actorResources=ActorResources(images={"fogbus2-a:1.0"}),
        ),
    ]
    with pytest.raises(Exception, match="No available actor for task: B"):
        Estimator(
            user=user,
            master=master,
            allActors=actors,
            systemPerformance=AllSystemPerformance(),
            isContainerMode=True,
        )


def test_map_index_sequence_to_actor_sequence(master_utils):
    est, user, master, actors, sp, app = _build(master_utils)

    seq = est.mapIndexSequenceToActorSequence([1, 1, 1, 1])
    assert [a.hostID for a in seq] == ["h1", "h1", "h1", "h1"]

    with pytest.raises(Exception, match="Individual length"):
        est.mapIndexSequenceToActorSequence([0, 0])


def test_map_host_id_sequences(master_utils):
    est, user, master, actors, sp, app = _build(master_utils)

    # hostID sequence from an index sequence (indexes[:-2] keeps 4 entries)
    assert est.mapIndexSequenceToHostIDSequence([0, 1, 0, 1, 0.5, 1.0]) == [
        "h0",
        "h1",
        "h0",
        "h1",
    ]

    # static helper: actor objects -> host IDs
    assert est.mapActorSequenceToHostIDSequence(actors) == ["h0", "h1"]

    # actor sequence -> index sequence round trip
    assert est.mapActorsSequenceToIndexSequence(
        [actors[1], actors[0], actors[1], actors[0]]
    ) == [1, 0, 1, 0]

    assert est.mapHostIDSequenceToIndexSequence(["h0", "h1", "h0", "h1"]) == [
        0,
        1,
        0,
        1,
    ]

    with pytest.raises(Exception, match="hostIDSequence length"):
        est.mapHostIDSequenceToIndexSequence(["h0"])


def test_convert_host_id_to_index(master_utils, monkeypatch):
    from utils.master.scheduler.estimator import estimator as est_module

    est, user, master, actors, sp, app = _build(master_utils)

    assert est_module.Estimator.covertHostIDToIndex("h1", actors) == 1

    with pytest.raises(Exception, match="No available actor"):
        est_module.Estimator.covertHostIDToIndex("h1", [])

    # unmatched hostID falls back to a random actor index
    monkeypatch.setattr(est_module, "randint", lambda lo, hi: 7)
    assert est_module.Estimator.covertHostIDToIndex("unknown", actors) == 7


def test_get_actor(master_utils):
    est, user, master, actors, sp, app = _build(master_utils)
    individual = est.mapIndexSequenceToActorSequence([0, 1, 0, 1])
    assert est.getActor(individual, app.tasksWithDependency["B"]) is actors[1]


def test_create_task_executor_naming(master_utils):
    est, user, master, actors, sp, app = _build(master_utils)
    te = est.createTaskExecutor(
        user=user, actor=actors[0], task=app.tasksWithDependency["A"]
    )

    assert te.name == "TaskExecutor-A-"
    assert te.nameConsistent == "TaskExecutor-A-_h0"
    assert te.nameLogPrinting.startswith("TaskExecutor-A-")
    assert te.nameLogPrinting.endswith("master-log")


# ---------------------------------------------------------------------------
# Estimator candidate lists apply the residency mask
# ---------------------------------------------------------------------------


def _masked_estimator(master_utils, tierMask):
    from utils.master.application.base import Application
    from utils.master.application.task.dependency.base import TaskWithDependency
    from utils.master.logger.allSystemPerformance import AllSystemPerformance
    from utils.master.registry.roles import Actor, Master, User
    from utils.master.scheduler.estimator import Estimator
    from utils.types import CPU, ActorResources, ComponentRole

    phi = TaskWithDependency("phi")
    free = TaskWithDependency("free")
    application = Application(
        name="masked",
        tasksWithDependency={"phi": phi, "free": free},
        entryTasks=[phi],
        tierMask=tierMask,
    )
    master = Master(
        role=ComponentRole.MASTER,
        addr=("10.0.0.1", 5001),
        hostID="hm",
        name="master",
        nameLogPrinting="master-log",
        nameConsistent="master_hm",
        componentID="m1",
    )
    user = User(
        application=application,
        addr=("10.0.0.9", 5009),
        hostID="hu",
        name="user",
        nameConsistent="user_hu",
        componentID="u1",
    )
    actors = [
        Actor(hostID="edge0", name="edge0", componentID="e",
              tier="edge",
              actorResources=ActorResources(cpu=CPU(cores=4))),
        Actor(hostID="fog0", name="fog0", componentID="f",
              tier="fog",
              actorResources=ActorResources(cpu=CPU(cores=4))),
        Actor(hostID="cloud0", name="cloud0", componentID="c",
              tier="cloud",
              actorResources=ActorResources(cpu=CPU(cores=8))),
    ]
    estimator = Estimator(
        user=user,
        master=master,
        allActors=actors,
        systemPerformance=AllSystemPerformance(),
        isContainerMode=False,
    )
    return estimator, actors


def test_estimator_candidate_list_applies_the_residency_mask(master_utils):
    """NSGA's chromosome domain is this list; it must not contain masked actors."""
    estimator, actors = _masked_estimator(
        master_utils, {"phi": ("edge", "fog")})

    assert [actor.hostID for actor in estimator.actorsByTaskName["phi"]] == [
        "edge0", "fog0"]
    assert [actor.hostID for actor in estimator.actorsByTaskName["free"]] == [
        "edge0", "fog0", "cloud0"]
    # The per-task chromosome bounds shrink with the list, so the GA cannot
    # even encode a cloud placement for the masked task.
    assert [
        len(candidates)
        for candidates in estimator.actorsByTaskName.values()
    ] == [2, 3]


def test_estimator_unmasked_application_is_unaffected(master_utils):
    estimator, actors = _masked_estimator(master_utils, {})
    for taskName in estimator.taskList:
        assert [actor.hostID for actor in estimator.actorsByTaskName[taskName]] == [
            "edge0", "fog0", "cloud0"]


def test_estimator_masked_class_with_no_candidate_fails_closed(master_utils):
    from utils.master.scheduler.tierMask import MaskUnsatisfiableError

    with pytest.raises(MaskUnsatisfiableError):
        _masked_estimator(master_utils, {"phi": ("gpu",)})
