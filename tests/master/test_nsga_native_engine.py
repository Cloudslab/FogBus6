"""Native GA engine tests for the OHNSGA/NSGA2 policies (post-pymoo).

The GA is heuristic, so we assert structure + quality, never exactness: the
decision covers every task with a valid actor, and the engine improves on the
best initial individual (elitism is preserved by the survivor selection). The
estimator is deterministic, so with a fixed ``seed`` the whole run is
reproducible. Mocks use the seeded MemoryDatabase application so the estimator
has a real DAG.
"""

from __future__ import annotations

import contextlib
import io
import random
from unittest.mock import MagicMock

import numpy as np
import pytest

# One seed used for every RNG source the scheduler path touches (see
# test_native_engine_improves_on_init).
SEED = 7


def _comp(role, addr, host_id=None):
    from utils.types import Component

    return Component(addr=addr, role=role, hostID=host_id, componentID="c1")


def _user_with_app(application):
    from utils.types import ComponentRole

    user = _comp(ComponentRole.USER, ("127.0.0.1", 50101), "h-u")
    user.application = application
    return user


def _scheduler(master_utils, cls_name, seed=42):
    from utils.master.application.database.memoryDB import MemoryDatabase
    from utils.master.scheduler.policies.nsga.nsga2 import NSGA2
    from utils.master.scheduler.policies.nsga.ohnsga import OHNSGA
    from utils.types import ComponentRole

    app = MemoryDatabase().readApplications()["NaiveFormulaParallelized"]
    user = _user_with_app(app)
    master = _comp(ComponentRole.MASTER, ("127.0.0.1", 5001), "h-m")
    actors = [
        _comp(ComponentRole.ACTOR, ("127.0.0.1", 50000), "h1"),
        _comp(ComponentRole.ACTOR, ("127.0.0.1", 50001), "h2"),
    ]
    cls = OHNSGA if cls_name == "OHNSGA" else NSGA2
    sched = cls(
        knownMasters=set(),
        minimumActors=1,
        generationNum=5,
        populationSize=10,
        basicComponent=MagicMock(),
        estimationThreadNum=2,
        isContainerMode=False,
        seed=seed,
    )
    return sched, user, master, actors


@pytest.mark.parametrize("cls_name", ["NSGA2", "OHNSGA"])
def test_native_engine_produces_valid_decision(
    master_utils, cls_name, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    sched, user, master, actors = _scheduler(master_utils, cls_name)
    from utils.master.logger.allSystemPerformance import AllSystemPerformance

    with contextlib.redirect_stdout(io.StringIO()):  # framework prints a lot
        decision = sched._schedule(
            user=user,
            master=master,
            allActors=actors,
            systemPerformance=AllSystemPerformance(),
            isContainerMode=False,
        )

    assert decision is not None
    # NSGA chromosomes carry the two load-balancing genes (a, b) appended to
    # the per-task indices; the decision's host mapping covers exactly the
    # tasks.
    n_tasks = len(user.application.tasksWithDependency)
    assert len(decision.indexSequence) == n_tasks + 2
    assert len(decision.indexToHostID) == n_tasks
    assert all(h in {a.hostID for a in actors} for h in decision.indexToHostID)


@pytest.mark.parametrize("cls_name", ["NSGA2", "OHNSGA"])
def test_native_engine_improves_on_init(
    master_utils, cls_name, tmp_path, monkeypatch
):
    """The GA must find a solution at least as good as the best initial
    individual — a regression guard on survivor-selection elitism."""
    monkeypatch.chdir(tmp_path)
    from utils.master.logger.allSystemPerformance import AllSystemPerformance

    # Seed EVERY RNG the scheduler path touches. seed=SEED only reaches the
    # NativeNSGA search (its own RandomState); the init population is drawn
    # from the GLOBAL np.random (randomPopulation.randint) and the global
    # `random` module (random.choice for the a/b factor genes). Leaving these
    # unpinned made the init draw — and therefore init_best — order/load
    # dependent across a full-suite run.
    random.seed(SEED)
    np.random.seed(SEED)

    sched, user, master, actors = _scheduler(master_utils, cls_name, seed=SEED)
    sp = AllSystemPerformance()

    # best initial individual's scalarized cost (deterministic estimator)
    sched.geneticProblem = sched.prepareGeneticProblem(
        user=user,
        master=master,
        allActors=actors,
        systemPerformance=sp,
        isContainerMode=False,
    )
    init = sched.generateInitPopulation(
        application=user.application, estimator=sched.geneticProblem.estimator
    )
    init_population = init[0] if isinstance(init, tuple) else init
    out = {}
    sched.geneticProblem._evaluate(init_population, out)
    init_best = float(np.min(out["F"]))

    # Re-seed so _schedule regenerates the exact population scored above.
    # Without this the GA starts from a SECOND random init draw and the
    # assertion compares the final cost against the best of a different
    # population (the historical full-suite flake).
    random.seed(SEED)
    np.random.seed(SEED)

    with contextlib.redirect_stdout(io.StringIO()):
        decision = sched._schedule(
            user=user,
            master=master,
            allActors=actors,
            systemPerformance=sp,
            isContainerMode=False,
        )

    # carried fitnesses + elitist survivors => final best <= init best
    assert decision.cost <= init_best + 1e-9
