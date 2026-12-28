"""NSGA / genetic-problem scheduler extras + scheduler tools.

Targets the last uncovered statements in the master scheduler's NSGA family
(``geneticProblem`` bounds/``getChoicesEachVariable``/scalarization, OHNSGA
history seeding, NSGA3 init population, ``Decision`` ``__str__``/``fromDict``,
native termination), the scaler base contract, the scheduler tools
(``genMachineIDForTaskHandler``, ``initSchedulerByName``), the builtin registry
loop, the weight-loader ``__main__`` block and the least-loaded policy's
``_cpu_load`` fallbacks.

The GA is deterministic under a fixed seed and the estimator is pure metric
math over a real DAG (all actors eligible in non-container mode), so behaviour
assertions are exact rather than heuristic.
"""

from __future__ import annotations

import io
import logging
import runpy
import sys
import types as _types
from hashlib import sha256
from unittest.mock import MagicMock

import pytest

# ---------------------------------------------------------------------------
# shared builders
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


def _build_roles(master_utils):
    """A real 4-task DAG, master, user and 3 actors (all eligible per task)."""
    from utils.master.logger.allSystemPerformance import AllSystemPerformance
    from utils.master.registry.roles import Actor, Master, User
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
            addr=(f"10.0.0.{11 + i}", 5011 + i),
            hostID=f"h{i}",
            name=f"actor{i}",
            nameConsistent=f"actor_h{i}",
            componentID=f"a{i}",
            actorResources=ActorResources(cpu=CPU(cores=1, frequency=1000.0)),
        )
        for i in range(3)
    ]
    return app, user, master, actors, AllSystemPerformance()


def _make_genetic_problem(master_utils, population_size=3, thread_num=2):
    from utils.master.scheduler.policies.nsga.geneticProblem.geneticProblem import (  # noqa: E501
        GeneticProblem,
    )

    app, user, master, actors, sp = _build_roles(master_utils)
    gp = GeneticProblem(
        user=user,
        master=master,
        systemPerformance=sp,
        allActors=actors,
        isContainerMode=False,
        populationSize=population_size,
        threadNum=thread_num,
    )
    return gp, app, user, master, actors


class _MockApp:
    nameWithLabel = "app"


class _MockUser:
    name = "u1"
    domainName = "d1"
    application = _MockApp()


# ---------------------------------------------------------------------------
# geneticProblem.py
# ---------------------------------------------------------------------------


def test_genetic_problem_constructor_bounds(master_utils):
    gp, *_ = _make_genetic_problem(master_utils)

    assert gp.variableNum == 4
    assert gp.n_var == 6
    assert gp.n_obj == 1
    # per-task actor indices (3 actors -> max index 2) + load-balance genes
    assert gp.lowerBound == [0, 0, 0, 0, 0.5, 0.1]
    assert gp.upperBound == [2, 2, 2, 2, 1, 1]
    assert gp.choicesEachVariable == [2, 2, 2, 2]
    assert len(gp.individualEvents) == gp.populationSize
    assert gp.evaluationRecords == []


def test_genetic_problem_evaluate_scalarization(master_utils):
    """_evaluate scalarizes cost as a*normalized + b*(right/M); every
    per-task index band contributes to right (0 -> 1, 1 -> .5, >=2 -> .01)."""
    gp, *_ = _make_genetic_problem(master_utils)
    rows = [
        [0, 1, 2, 0, 0.5, 1.0],
        [2, 0, 1, 2, 0.6, 0.8],
        [1, 2, 0, 1, 0.4, 0.9],
    ]
    out = {}
    gp._evaluate(rows, out)

    assert len(out["F"]) == 3
    max_cost = max(gp.result)
    expected = []
    for i, row in enumerate(rows):
        right = 0.0
        for x in row[:-2]:
            if x < 1:
                right += 1
            elif x < 2:
                right += 0.5
            else:
                right += 0.01
        right /= len(row) - 2
        expected.append(row[-2] * (gp.result[i] / max_cost) + row[-1] * right)
    assert out["F"].tolist() == pytest.approx(expected)
    assert gp.evaluationRecords == [min(out["F"])]
    # out['F'] aliases the scalarized array
    assert out["F"] is gp.resultAB


def test_genetic_problem_get_choices_each_variable(master_utils):
    gp, *_ = _make_genetic_problem(master_utils)
    # the estimator's task->actors mapping drives the per-task max indices
    assert gp.getChoicesEachVariable(gp.estimator.actorsByTaskName) == [
        2,
        2,
        2,
        2,
    ]


def test_genetic_problem_get_choices_empty_actor_slot(master_utils):
    """An empty actor list builds the guard Exception but does not raise;
    the slot degrades to -1 (pre-existing non-raising guard, documented).

    The list is pre-sized from the *argument*, so the argument length must
    mirror the estimator's task count or the write raises IndexError.
    """
    gp, *_ = _make_genetic_problem(master_utils)
    gp.estimator.actorsByTaskName = {"A": [], "B": [gp.estimator.allActors[0]]}
    assert gp.getChoicesEachVariable({"A": None, "B": None}) == [-1, 0]


# ---------------------------------------------------------------------------
# ohnsga.py / nsga3.py
# ---------------------------------------------------------------------------


def _make_ohnsga(master_utils, population_size=6, seed=3):
    from utils.master.scheduler.policies.nsga.ohnsga import OHNSGA

    app, user, master, actors, sp = _build_roles(master_utils)
    sched = OHNSGA(
        knownMasters=set(),
        minimumActors=1,
        generationNum=5,
        populationSize=population_size,
        basicComponent=MagicMock(),
        estimationThreadNum=2,
        isContainerMode=False,
        seed=seed,
    )
    sched.geneticProblem = sched.prepareGeneticProblem(
        user=user,
        master=master,
        allActors=actors,
        systemPerformance=sp,
        isContainerMode=False,
    )
    return sched, app, user, master, actors, sp


def test_ohnsga_generate_init_population_seeds_history(master_utils):
    """decisionHistory -> understandHistory -> fillWithRandomIndexSequence.

    The else branch (name already in decisionHistory) is exercised; the
    scalarized history batch drives the returned constraint vector.
    """
    from utils.master.scheduler.types.decision import Decision

    sched, app, user, *_ = _make_ohnsga(master_utils)
    host_ids = [f"h{i % 3}" for i in range(4)]
    decision = Decision(
        user=user,
        indexSequence=list(host_ids),
        indexToHostID=list(host_ids),
        schedulingTime=1.0,
        evaluationRecord=[0.5],
    )
    # 4 records so int(4 * historyRatio) == 2 history individuals are kept
    sched.decisionHistory[app.nameWithLabel] = [decision] * 4

    init = sched.generateInitPopulation(
        application=app, estimator=sched.geneticProblem.estimator
    )

    assert isinstance(init, tuple)
    pop, cv = init
    assert pop.shape == (6, 6)  # populationSize x (4 tasks + 2 factors)
    assert cv.shape == (6,)
    # one evaluation batch ran inside fillWithRandomIndexSequence
    assert len(sched.geneticProblem.evaluationRecords) == 1
    # the per-task index genes stay within the actor-index bounds
    assert (pop[:, :4] >= 0).all() and (pop[:, :4] <= 2).all()


def test_ohnsga_understand_history_maps_host_ids(master_utils):
    """understandHistory maps each decision's hostID sequence to an index
    sequence via the estimator (hostIDs -> task actor indices)."""
    from utils.master.scheduler.policies.nsga.ohnsga import OHNSGA
    from utils.master.scheduler.types.decision import Decision

    sched, app, user, *_ = _make_ohnsga(master_utils)
    host_ids = ["h0", "h1", "h2", "h0"]
    decision = Decision(
        user=user,
        indexSequence=list(host_ids),
        indexToHostID=list(host_ids),
        schedulingTime=1.0,
        evaluationRecord=[0.5],
    )
    index_sequences = OHNSGA.understandHistory(
        [decision], sched.geneticProblem.estimator
    )
    assert index_sequences == [[0, 1, 2, 0]]


def test_ohnsga_fill_with_random_seeds_history_rows(master_utils, monkeypatch):
    """Seeded history rows are extended with the factor genes and shuffled
    into the population (each seeded row is a permutation of its chromosome)."""
    import numpy as np
    from utils.master.scheduler.types.decision import Decision

    sched, app, user, *_ = _make_ohnsga(master_utils)
    host_ids = ["h0", "h1", "h2", "h0"]
    decision = Decision(
        user=user,
        indexSequence=list(host_ids),
        indexToHostID=list(host_ids),
        schedulingTime=1.0,
        evaluationRecord=[0.5],
    )
    sched.decisionHistory[app.nameWithLabel] = [decision] * 4
    recorded = {}

    def fake_evaluate(pop, out):
        recorded["pop"] = pop.copy()
        out["F"] = np.zeros(len(pop))

    monkeypatch.setattr(sched.geneticProblem, "_evaluate", fake_evaluate)
    init = sched.generateInitPopulation(
        application=app, estimator=sched.geneticProblem.estimator
    )

    pop, cv = init
    assert pop.shape == (6, 6)
    # with numDecisionToUse == 2, rows 0-1 hold shuffled [0,1,2,0,A0,B0]
    expected = sorted([0.0, 1.0, 2.0, 0.0, sched.A[0], sched.B[0]])
    for row in (pop[0], pop[1]):
        assert sorted(float(x) for x in row) == pytest.approx(expected)
    assert cv.shape == (6,)
    assert recorded["pop"].shape == (6, 6)


def test_ohnsga_fill_with_random_no_history(master_utils):
    """Without decisionHistory the population is purely random (tuple form)."""
    sched, app, user, *_ = _make_ohnsga(master_utils, seed=11)
    init = sched.generateInitPopulation(
        application=app, estimator=sched.geneticProblem.estimator
    )
    assert isinstance(init, tuple)
    pop, cv = init
    assert pop.shape == (6, 6)
    assert cv.shape == (6,)


def test_nsga3_constructor_and_init_population(master_utils):
    from utils.master.scheduler.policies.nsga.nsga3 import NSGA3

    app, user, master, actors, sp = _build_roles(master_utils)
    sched = NSGA3(
        knownMasters=set(),
        minimumActors=1,
        generationNum=5,
        populationSize=6,
        basicComponent=MagicMock(),
        estimationThreadNum=2,
        isContainerMode=False,
        seed=3,
    )

    assert sched.name == "NSGA3"
    assert sched.historyRatio == 0.5

    sched.geneticProblem = sched.prepareGeneticProblem(
        user=user,
        master=master,
        allActors=actors,
        systemPerformance=sp,
        isContainerMode=False,
    )
    init = sched.generateInitPopulation(application=app, estimator=None)

    # returns a plain array (no constraint vector) shaped populationSize x n_var
    assert init.shape == (6, 6)
    assert (init[:, :4].min() >= 0) and (init[:, :4].max() <= 2)
    assert (init[:, 4:] > 0).all() and (init[:, 4:] < 1).all()


# ---------------------------------------------------------------------------
# decision.py
# ---------------------------------------------------------------------------


def test_decision_str_contains_fields(master_utils):
    from utils.master.scheduler.types.decision import Decision

    d = Decision(
        user=_MockUser(),
        indexSequence=["0"],
        indexToHostID={"0": "h0"},
        schedulingTime=1.5,
    )
    text = str(d)
    assert "schedulingTime" in text
    assert "indexToHostID" in text
    assert "indexSequence" in text


def test_decision_repr_uses_name_and_cost(master_utils):
    from utils.master.scheduler.types.decision import Decision

    d = Decision(
        user=_MockUser(),
        indexSequence=["0"],
        indexToHostID={"0": "h0"},
        schedulingTime=1.5,
        cost=2.5,
    )
    assert repr(d) == "app, 2.50"


def test_decision_from_dict_round_trip(master_utils):
    from utils.master.scheduler.types.decision import Decision

    user = _MockUser()
    in_dict = {
        "user": user,
        "indexSequence": ["0", "1"],
        "indexToHostID": {"0": "h0", "1": "h1"},
        "schedulingTime": 3.5,
        "evaluationRecord": [1.0, 2.0],
        "cost": 7.0,
    }
    d = Decision.fromDict(in_dict)

    assert d.user is user
    assert d.indexSequence == ["0", "1"]
    assert d.indexToHostID == {"0": "h0", "1": "h1"}
    assert d.schedulingTime == 3.5
    assert d.evaluationRecord == [1.0, 2.0]
    assert d.cost == 7.0


# ---------------------------------------------------------------------------
# genMachineIDForTaskHandler.py
# ---------------------------------------------------------------------------


def test_gen_machine_id_for_task_handler_deterministic_sha256(master_utils):
    from utils.master.scheduler.tools.genMachineIDForTaskHandler import (
        genMachineIDForTaskHandler,
    )

    mid = genMachineIDForTaskHandler("user-1", "worker-2", "machine")
    expected = sha256(
        ("machine" + "user-1" + "worker-2").encode("utf-8")
    ).hexdigest()
    assert mid == expected
    assert mid == genMachineIDForTaskHandler("user-1", "worker-2", "machine")
    # concatenation order is machineName + user + worker -> swap changes hash
    assert genMachineIDForTaskHandler(
        "a", "b", "c"
    ) != genMachineIDForTaskHandler("b", "a", "c")


def test_gen_machine_id_for_task_handler_empty_inputs(master_utils):
    from utils.master.scheduler.tools.genMachineIDForTaskHandler import (
        genMachineIDForTaskHandler,
    )

    assert genMachineIDForTaskHandler("", "", "") == sha256(b"").hexdigest()


# ---------------------------------------------------------------------------
# baseScaler/base.py
# ---------------------------------------------------------------------------


def test_scaler_abstract_scale_contract(master_utils):
    """Scaler is a plain abstractmethod class (no ABCMeta), so direct
    instantiation works and the abstract hook raises NotImplementedError."""
    from utils.master.scheduler.baseScaler.base import Scaler

    scaler = Scaler(
        schedulerName="X", minimumActors=1, basicComponent=MagicMock()
    )
    assert scaler.schedulerName == "X"
    assert scaler.minimumActors == 1
    with pytest.raises(NotImplementedError):
        scaler.scale()


def test_scaler_notify_user_sends_connect_to_new_master(master_utils):
    from utils.master.scheduler.baseScaler.base import Scaler
    from utils.types import MessageSubType, MessageType

    basic = MagicMock()
    scaler = Scaler(schedulerName="X", minimumActors=1, basicComponent=basic)
    another_master = MagicMock()
    another_master.addr = ("10.0.0.5", 5005)
    user = _MockUser()

    scaler.notifyUser(user, another_master)

    basic.sendMessage.assert_called_once()
    _, kwargs = basic.sendMessage.call_args
    assert kwargs["messageType"] == MessageType.SCALING
    assert kwargs["messageSubType"] == MessageSubType.CONNECT_TO_NEW_MASTER
    assert kwargs["data"] == {"masterAddr": ["10.0.0.5", 5005]}
    assert kwargs["destination"] is user


# ---------------------------------------------------------------------------
# native/termination.py
# ---------------------------------------------------------------------------


def test_should_stop_generation_limit_and_tolerance(master_utils):
    from utils.master.scheduler.policies.nsga.native.termination import (
        should_stop,
    )

    # gen >= generation_num
    assert (
        should_stop(gen=10, best_f_history=[0.5, 0.5], generation_num=10)
        is True
    )
    # convergence within F_TOL on the last two recorded bests
    assert (
        should_stop(gen=5, best_f_history=[1.0, 1.0 + 5e-9], generation_num=10)
        is True
    )
    # neither condition met
    assert (
        should_stop(gen=5, best_f_history=[1.0, 2.0], generation_num=10)
        is False
    )
    # too few history points to judge convergence
    assert should_stop(gen=0, best_f_history=[], generation_num=10) is False


# ---------------------------------------------------------------------------
# weights.py __main__ block
# ---------------------------------------------------------------------------


class _StubApplication:
    def __init__(self, name):
        self.name = name


class _StubTask:
    def __init__(self, name):
        self.name = name


def _install_dependencies_stub():
    if "dependencies" in sys.modules:
        return
    dep = _types.ModuleType("dependencies")
    dep.Application = _StubApplication
    dep.Task = _StubTask
    dep.loadDependencies = lambda: ({}, {})
    sys.modules["dependencies"] = dep


def test_weights_main_block_runs_both_loaders(master_utils, monkeypatch):
    """Re-execute weights.py as __main__ so lines 161-163 run against
    header-only profiler CSVs and the stubbed loadDependencies."""
    _install_dependencies_stub()
    import weights as w

    edge_header = (
        "app,resolution,source,destination,medianReceived,medianSent,"
        "lowestRecv,highestRecv,lowestSend,highestSend\n"
    )
    task_header = (
        "app,resolution,task,medianProcessing,medianCalls,cpuFrequency\n"
    )

    def fake_open(path, *a, **k):
        return io.StringIO(edge_header if "Edges" in str(path) else task_header)

    monkeypatch.setattr("builtins.open", fake_open)
    runpy.run_path(str(w.__file__), run_name="__main__")


# ---------------------------------------------------------------------------
# sec_conec_policy/policies/least_loaded.py
# ---------------------------------------------------------------------------


def test_least_loaded_cpu_load_fallbacks(master_utils):
    from sec_conec_policy.policies.least_loaded import _cpu_load

    # no actorResources attribute
    assert _cpu_load(object()) == 0
    # actorResources present but no cpu
    res = MagicMock()
    del res.cpu
    actor = MagicMock()
    actor.actorResources = res
    assert _cpu_load(actor) == 0
    # cpu present but no total
    cpu = MagicMock()
    del cpu.total
    actor2 = MagicMock()
    actor2.actorResources = MagicMock()
    actor2.actorResources.cpu = cpu
    assert _cpu_load(actor2) == 0
    # full chain returns the recorded total
    actor3 = MagicMock()
    actor3.actorResources = MagicMock()
    actor3.actorResources.cpu = MagicMock()
    actor3.actorResources.cpu.total = 42
    assert _cpu_load(actor3) == 42


def test_least_loaded_schedule_with_bare_actors(master_utils):
    from sec_conec_policy.policies.least_loaded import LeastLoadedScheduler

    class _BareApp:
        taskNameList = ["t1", "t2"]

    class _BareUser:
        application = _BareApp()

    class _BareActor:
        def __init__(self, hostID):
            self.hostID = hostID
            self.domainName = "d1"

    sched = LeastLoadedScheduler()
    d = sched._schedule(
        user=_BareUser(), allActors=[_BareActor("h0"), _BareActor("h1")]
    )
    # every host reports load 0 -> min() picks the first for each task
    assert d.indexSequence == ["0", "0"]
    assert d.indexToHostID == {"0": "h0"}
    assert sched.getBestMaster() is None
    assert sched.prepareScaler() is None


# ---------------------------------------------------------------------------
# sec_conec_policy/builtin.py
# ---------------------------------------------------------------------------


def test_register_builtin_schedulers_imports_all(master_utils):
    import sec_conec_policy.builtin as bi

    assert bi.register_builtin_schedulers() is True


def test_register_builtin_schedulers_logs_import_error(
    master_utils, monkeypatch, caplog
):
    import builtins

    import sec_conec_policy.builtin as bi

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "utils.master.scheduler.policies.schedulerRoundRobinPolicy":
            raise ImportError("missing dependency")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with caplog.at_level(logging.WARNING, logger="sec_conec_policy.builtin"):
        assert bi.register_builtin_schedulers() is True
    assert any(
        "Failed to import builtin policy module" in r.message
        for r in caplog.records
    )


# ---------------------------------------------------------------------------
# initSchedulerByName.py / schedulerRandomPolicy.py
# ---------------------------------------------------------------------------


class _ParsedArgs:
    estimationThreadNum = 6

    def __contains__(self, key):
        return key == "estimationThreadNum"


def test_init_scheduler_by_name_forwards_estimation_thread_num(
    master_utils, monkeypatch
):
    import importlib

    # tools/__init__ re-exports the initSchedulerByName *function*, so use
    # importlib to reach the module object itself for the get_scheduler patch.
    isn = importlib.import_module(
        "utils.master.scheduler.tools.initSchedulerByName"
    )
    captured = {}

    def fake_get(name, **kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(isn, "get_scheduler", fake_get)
    isn.initSchedulerByName(
        knownMasters=set(),
        minimumActors=1,
        schedulerName="Random",
        basicComponent=MagicMock(),
        isContainerMode=False,
        parsedArgs=_ParsedArgs(),
    )

    assert captured["estimationThreadNum"] == 6
    assert captured["populationSize"] == 200
    assert captured["generationNum"] == 100


def test_random_get_best_master_returns_member(master_utils, monkeypatch):
    import utils.master.scheduler.policies.schedulerRandomPolicy as rp

    monkeypatch.setattr(rp, "randint", lambda a, b: 0)
    sched = rp.SchedulerRandomPolicy(isContainerMode=False)
    m1 = object()
    m2 = object()
    assert sched.getBestMaster(user=_MockUser(), knownMasters=[m1, m2]) is m1
