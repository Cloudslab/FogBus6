"""Gates for the deployed fused mode.

The paper compares two modes of one application: every stage in its own process, or
every stage in one process. That is only a comparison of *modes* if both sides run
the same computation, and the two sides live in different files --- the container's
vendored task classes, and a fused counterpart that imports them. These tests hold
the four things that could silently drift:

1. **Coverage.** Every application the master can submit has a fused counterpart,
   so no campaign can discover halfway through that one of them is missing.
2. **The same DAG.** The fused order is a topological order of the same tasks, so a
   fan-out is serialised rather than skipped or run out of order.
3. **The same answer.** The fused task computes what the distributed chain computes
   --- equal payloads, every stage's side effect present --- because a fused mode
   that produced a different answer would make every latency comparison meaningless.
4. **The same registration on both sides.** ``initTask`` builds the task and the
   master's Memory database serves a one-node DAG for it.

The live measurement is the fleet campaign (``experiments/fogbus6/
e20_continuum_modes.py``), not a unit test; nothing here starts a deployment.
"""

from __future__ import annotations

import pytest

#: Applications whose fused counterpart is checked against their distributed DAG.
#: S08 is included because it is the only one with a fan-out, and a fan-out is the
#: case where "one process" has to serialise two branches.
APPLICATIONS = (
    "CameraCapturePipeline6",
    "SplitInference5",
    "CloudGameLoop6",
    "WearableECG6",
    "UAVSurveyFlight6",
    "SurtracTraffic5",
    "SurveillanceCascade9",
    "DeFogTrafficONNX5",
    "PhysioNetMITBIH6",
)


def _fused_module(utils_importer):
    utils_importer("taskExecutor")
    from utils.taskExecutor.tasks import fusedApplications
    return fusedApplications


def _master_applications(utils_importer):
    """Build every application the master registers, as plain data.

    The application objects are reduced to ``{name: {task: (parents, children)}}``
    before the taskExecutor copy of ``utils`` replaces master's in ``sys.modules``,
    so both sides can be read in one test without holding two packages at once.
    """
    utils_importer("master")
    from utils.master.application.database.memoryDB import (
        SEEDED_APPLICATION_FACTORIES,
    )

    built = {}
    for name, factory in SEEDED_APPLICATION_FACTORIES.items():
        application = factory()
        built[name] = {
            task_name: ({parent.name for parent in task.parents},
                        {child.name for child in task.children})
            for task_name, task in application.tasksWithDependency.items()
        }
    return built


def test_every_implemented_application_has_a_fused_chain(fake_env, utils_importer):
    fused = _fused_module(utils_importer)
    for application_name in APPLICATIONS:
        assert application_name in fused.FUSED_CHAINS, (
            f"{application_name} has no fused chain: the fleet could not run it in "
            f"the fused mode the paper evaluates")


def test_fused_task_name_round_trips(fake_env, utils_importer):
    fused = _fused_module(utils_importer)
    for application_name in APPLICATIONS:
        task_name = fused.fused_task_name(application_name)
        assert task_name == f"Fused{application_name}"
        assert fused.fused_application_of(task_name) == application_name
    assert fused.fused_application_of("SurveillanceCapture") is None
    assert fused.fused_application_of("FusedNotAnApplication") is None


def test_master_registers_a_fused_counterpart_for_every_application(
        fake_env, utils_importer):
    registered = _master_applications(utils_importer)
    for application_name in APPLICATIONS:
        assert application_name in registered, f"{application_name} is not registered"
        fused_name = f"Fused{application_name}"
        assert fused_name in registered, (
            f"no fused counterpart registered for {application_name}")
        # One task node, no edges: fusing means one executor, and a chain of
        # one-task layers would start one per stage again.
        assert list(registered[fused_name]) == [fused_name]
        assert registered[fused_name][fused_name] == (set(), set())


@pytest.mark.parametrize("application_name", APPLICATIONS)
def test_fused_order_is_a_topological_order_of_the_same_dag(
        fake_env, utils_importer, application_name):
    distributed = _master_applications(utils_importer)[application_name]
    fused = _fused_module(utils_importer)
    stages = [make().taskName for make in fused.FUSED_CHAINS[application_name]]

    assert set(stages) == set(distributed), (
        f"{application_name}: fused stages {sorted(set(stages))} differ from "
        f"distributed tasks {sorted(distributed)}")
    assert len(stages) == len(set(stages)), f"{application_name}: a stage repeats"

    position = {stage: index for index, stage in enumerate(stages)}
    for task_name, (parents, _children) in distributed.items():
        for parent in parents:
            assert position[parent] < position[task_name], (
                f"{application_name}: {task_name} runs before its parent {parent}")


@pytest.mark.parametrize("application_name", APPLICATIONS)
def test_fused_task_computes_what_the_distributed_chain_computes(
        fake_env, utils_importer, application_name):
    """Same payload in, same payload out, field for field.

    The comparison is against the deployed stages constructed separately in the
    application's own order, so a fused chain that dropped, duplicated or reordered
    a stage fails on the payload rather than on a timing nobody can attribute.
    """
    fused = _fused_module(utils_importer)
    payload = {"seed": 11}

    fused_result = fused.FusedApplication(application_name).exec(dict(payload))

    chained = dict(payload)
    for make in fused.FUSED_CHAINS[application_name]:
        chained = make().exec(chained)

    # The fused task records its own stage split; everything else must agree,
    # including types, because the result crosses the wire pickled.
    observed = {key for key in fused_result
                if key not in {"fused_stages_ms", "fused_stage_count"}}
    assert observed == set(chained), (
        f"{application_name}: fused and distributed produced different fields")
    for key in observed:
        assert fused_result[key] == chained[key], (
            f"{application_name}: field {key!r} differs between modes")
        assert type(fused_result[key]) is type(chained[key])
    assert fused_result["fused_stage_count"] == len(fused.FUSED_CHAINS[application_name])


def test_fused_cascade_serialises_the_branches(fake_env, utils_importer):
    """S08 fans out after motion_gate; one process runs the branches in turn."""
    fused = _fused_module(utils_importer)
    result = fused.FusedApplication("SurveillanceCascade9").exec({"seed": 3})
    stages = result["fused_stages_ms"]

    assert list(stages) == [
        "SurveillanceCapture", "SurveillanceDownscale", "SurveillanceMotionGate",
        "SurveillanceDetect", "SurveillanceNms", "SurveillanceSceneStats",
        "SurveillanceTrack", "SurveillanceClassify", "SurveillanceAlert"]
    assert all(value >= 0.0 for value in stages.values())
    assert result["fused_stage_count"] == 9


def test_fused_task_is_reachable_through_the_task_registry(fake_env, utils_importer):
    """``initTask`` is the only way the executor can build a task from a name."""
    utils_importer("taskExecutor")
    from utils.taskExecutor.tools.initTask import initTask

    for application_name in APPLICATIONS:
        task = initTask(f"Fused{application_name}")
        assert task is not None, f"Fused{application_name} has no task implementation"
        assert task.taskName == f"Fused{application_name}"
        assert task.application_name == application_name
    # The distributed names must still resolve to their own classes.
    assert initTask("S09_encode") is not None
    assert initTask("SurveillanceCapture") is not None


def test_unknown_fused_application_is_rejected(fake_env, utils_importer):
    fused = _fused_module(utils_importer)
    with pytest.raises(KeyError):
        fused.FusedApplication("NotAnApplication")


def test_fused_wave_parallel_matches_sequential_outputs(fake_env, utils_importer):
    fused = _fused_module(utils_importer)
    seq_app = fused.FusedApplication("SurveillanceCascade9", wave_workers=1)
    par_app = fused.FusedApplication("SurveillanceCascade9", wave_workers=2)
    try:
        seq_res = seq_app.exec({"seed": 7})
        par_res = par_app.exec({"seed": 7})
    finally:
        par_app.close()

    assert "fused_wave_workers" not in seq_res
    assert par_res["fused_wave_workers"] == 2
    assert par_res["fused_stage_count"] == seq_res["fused_stage_count"] == 9
    assert list(par_res["fused_stages_ms"]) == list(seq_res["fused_stages_ms"])

    meta_keys = {"fused_stages_ms", "fused_stage_count", "fused_wave_workers"}
    seq_functional = {k: v for k, v in seq_res.items() if k not in meta_keys}
    par_functional = {k: v for k, v in par_res.items() if k not in meta_keys}
    assert par_functional == seq_functional


def test_fused_fits_memory_bounds(fake_env, utils_importer):
    fused = _fused_module(utils_importer)
    for app_name in APPLICATIONS:
        assert app_name in fused.ESTIMATED_FUSED_RSS_MB
        assert fused.ESTIMATED_FUSED_RSS_MB[app_name] > 0.0
    assert fused.ESTIMATED_FUSED_RSS_MB["SurveillanceCascade9"] == pytest.approx(215.0)
    assert fused.ESTIMATED_FUSED_RSS_MB["DeFogTrafficONNX5"] == pytest.approx(240.0)

    assert fused.fused_fits_memory("SurveillanceCascade9", None) is True
    assert fused.fused_fits_memory("SurveillanceCascade9", float("inf")) is True
    assert fused.fused_fits_memory("SurveillanceCascade9", 512.0) is True
    assert fused.fused_fits_memory("SurveillanceCascade9", 200.0) is False
    assert fused.fused_fits_memory("SurveillanceCascade9", 240.0, safety_factor=1.15) is False
    assert fused.fused_fits_memory("SurveillanceCascade9", 248.0, safety_factor=1.15) is True
    assert fused.fused_fits_memory("DeFogTrafficONNX5", 256.0) is False
    assert fused.fused_fits_memory("UnknownApp", 180.0, safety_factor=1.15) is False
    assert fused.fused_fits_memory("UnknownApp", 200.0, safety_factor=1.15) is True
    assert fused.fused_fits_memory("WearableECG6", 0.0) is False
