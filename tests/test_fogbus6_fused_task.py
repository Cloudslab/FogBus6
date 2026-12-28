"""E1's fused fast path: one task that executes the four-step chain in-process.

What is pinned here
-------------------
1. **The fused task computes what the four-task chain computes.** Not "the same
   formula": the *same vendored classes*, run over the same payload object in
   the same order, for several inputs. A fused path that computes something
   different is worse than no fused path, so this is the load-bearing test.
2. **The counter-increment asymmetry is preserved.** ``NaiveFormula0`` and
   ``NaiveFormula1`` increment ``a``/``b``/``c`` and ``NaiveFormula2`` does
   not, so the final payload holds ``a + 2`` and ``resultPart2`` is evaluated
   at ``a + 2``. A hand-written "clean" re-implementation would land on the
   wrong branch, so the pinned expectation below is the falsifier.
3. **The deployed registrations resolve.** ``initTask`` builds the task, the
   user actuator factory builds the application, and the master's memory
   database seeds an application whose DAG is that one task.

No deployment runs here, so the test is fast; the live measurement is E1
(``experiments/fogbus6/e20_continuum_modes.py``), not a unit test.
"""

from __future__ import annotations

from queue import Empty, Queue
from unittest.mock import MagicMock

import pytest

#: (a, b, c) inputs. Includes 1s (the smallest nonzero payload the deployed
#: driver sends) and payloads where the increments change ``resultPart2``.
INPUTS = ((1, 1, 1), (2, 3, 4), (3, 2, 1), (5, 7, 4), (1, 2, 3))


def _fused_task(utils_importer):
    utils_importer("taskExecutor")
    from utils.taskExecutor.tasks.fusedNaiveFormulaSerialized import (
        FusedNaiveFormulaSerialized,
    )

    return FusedNaiveFormulaSerialized()


def _four_step_chain(utils_importer):
    """The deployed chain, as four instances called in order, in-process."""
    utils_importer("taskExecutor")
    from utils.taskExecutor.tasks.naiveFormula0 import NaiveFormula0
    from utils.taskExecutor.tasks.naiveFormula1 import NaiveFormula1
    from utils.taskExecutor.tasks.naiveFormula2 import NaiveFormula2
    from utils.taskExecutor.tasks.naiveFormula3 import NaiveFormula3

    return (NaiveFormula0(), NaiveFormula1(), NaiveFormula2(), NaiveFormula3())


@pytest.mark.parametrize("a,b,c", INPUTS)
def test_fused_task_matches_the_four_step_chain(fake_env, utils_importer, a, b, c):
    fused = _fused_task(utils_importer)
    payload = {"a": a, "b": b, "c": c}
    fused_out = fused.exec(dict(payload))

    chain = _four_step_chain(utils_importer)
    chained = dict(payload)
    for task in chain:
        chained = task.exec(chained)

    assert fused_out == chained
    # Types too: the terminal payload must pickle to the same bytes, because
    # the live comparison reads the result back over the wire.
    assert {k: type(v) for k, v in fused_out.items()} == {
        k: type(v) for k, v in chained.items()
    }


def test_fused_task_pins_the_counter_increment_asymmetry(fake_env, utils_importer):
    """a=b=c=1 -> 3 + 0.5 + 2.0 = 5.5, and a,b,c end at 3, not 4.

    Step 0 evaluates at 1s and bumps to 2s; step 1 evaluates at 2s and bumps to
    3s; step 2 evaluates at 3s and does *not* bump. If step 2 had incremented,
    ``resultPart2`` would be 1/4 + 2/4 + 3/4 = 1.5 and the answer would be 5.0.
    """
    fused = _fused_task(utils_importer)
    out = fused.exec({"a": 1, "b": 1, "c": 1})

    assert out["resultPart0"] == 3
    assert out["resultPart1"] == 0.5
    assert out["resultPart2"] == 1.0 / 3.0 + 2.0 / 3.0 + 3.0 / 3.0
    assert out["finalResult"] == 5.5
    assert out["finalResult"] != 5.0  # the wrong-branch value
    # Two increments, not three and not four.
    assert (out["a"], out["b"], out["c"]) == (3, 3, 3)


def test_fused_task_pins_arithmetic_for_a_non_unit_payload(fake_env, utils_importer):
    """a=2,b=3,c=4: 9 + 9/41 + (1/4 + 2/5 + 3/6), counters end at +2."""
    fused = _fused_task(utils_importer)
    out = fused.exec({"a": 2, "b": 3, "c": 4})

    assert out["resultPart0"] == 9
    assert out["resultPart1"] == 9 / 41
    assert out["resultPart2"] == 1 / 4 + 2 / 5 + 3 / 6
    assert out["finalResult"] == 9 + 9 / 41 + (1 / 4 + 2 / 5 + 3 / 6)
    assert (out["a"], out["b"], out["c"]) == (4, 5, 6)


def test_fused_task_delegates_to_the_vendored_classes(fake_env, utils_importer):
    """The fused task must run the vendored implementations, not copies."""
    utils_importer("taskExecutor")
    from utils.taskExecutor.tasks.fusedNaiveFormulaSerialized import (
        FusedNaiveFormulaSerialized,
    )
    from utils.taskExecutor.tasks.naiveFormula0 import NaiveFormula0
    from utils.taskExecutor.tasks.naiveFormula1 import NaiveFormula1
    from utils.taskExecutor.tasks.naiveFormula2 import NaiveFormula2
    from utils.taskExecutor.tasks.naiveFormula3 import NaiveFormula3

    task = FusedNaiveFormulaSerialized()
    assert [type(step) for step in task.chain] == [
        NaiveFormula0,
        NaiveFormula1,
        NaiveFormula2,
        NaiveFormula3,
    ]


def test_init_task_resolves_the_fused_task(fake_env, utils_importer):
    utils_importer("taskExecutor")
    from utils.taskExecutor.tasks.base import BaseTask
    from utils.taskExecutor.tools.initTask import initTask

    task = initTask("FusedNaiveFormulaSerialized")
    assert isinstance(task, BaseTask)
    assert task.taskName == "FusedNaiveFormulaSerialized"
    assert task.taskID == 112


def test_init_actuator_resolves_the_fused_application(fake_env, utils_importer):
    utils_importer("user")
    from utils.user.tools.initActuator import initActuator

    actuator = initActuator(
        "FusedNaiveFormulaSerialized", basicComponent=MagicMock()
    )
    assert actuator is not None
    assert actuator.appName == "FusedNaiveFormulaSerialized"


def test_memory_db_seeds_the_fused_application(fake_env, utils_importer):
    """The master's Memory database must serve the single-task fused DAG."""
    utils_importer("master")
    from utils.master.application.database.memoryDB import (
        SEEDED_APPLICATION_FACTORIES,
        MemoryDatabase,
    )

    assert "FusedNaiveFormulaSerialized" in SEEDED_APPLICATION_FACTORIES
    database = MemoryDatabase()
    applications = database.readApplications()
    assert "FusedNaiveFormulaSerialized" in applications

    application = applications["FusedNaiveFormulaSerialized"]
    assert list(application.tasksWithDependency) == ["FusedNaiveFormulaSerialized"]
    task = application.tasksWithDependency["FusedNaiveFormulaSerialized"]
    assert task.parents == set()
    assert task.children == set()
    assert [entry.name for entry in application.entryTasks] == [
        "FusedNaiveFormulaSerialized"
    ]
    assert "FusedNaiveFormulaSerialized" in database.readTasks()
    # The baseline stays intact: the fused arm must not perturb the control.
    assert "NaiveFormulaSerialized" in applications


def test_fused_application_submits_exactly_one_task(
    fake_env, utils_importer, monkeypatch
):
    """One submission is the whole point: the four steps run inside it."""
    utils_importer("user")
    from utils.user.applications.fusedNaiveFormulaSerialized import (
        FusedNaiveFormulaSerialized,
    )

    app = FusedNaiveFormulaSerialized.__new__(FusedNaiveFormulaSerialized)
    app.basicComponent = MagicMock()
    app.appName = "FusedNaiveFormulaSerialized"
    app.dataToSubmit = Queue()
    app.resultForActuator = Queue()
    app.responseTime = MagicMock()
    app.responseTimeCount = 0

    monkeypatch.setattr("builtins.input", lambda prompt="": "2")
    final = {
        "a": 4,
        "b": 4,
        "c": 4,
        "resultPart0": 6,
        "resultPart1": 4 / 8,
        "resultPart2": 1 / 4 + 2 / 4 + 3 / 4,
        "finalResult": 7.5,
    }
    app.resultForActuator.put(dict(final))

    app._run()

    assert app.dataToSubmit.qsize() == 1
    assert app.dataToSubmit.get() == {"a": 2, "b": 2, "c": 2}
    with pytest.raises(Empty):
        app.dataToSubmit.get_nowait()
    assert app.responseTimeCount == 1
    app.responseTime.update.assert_called_once()
    # The actuator's terminal payload is the fused task's dict, formatted the
    # way the baseline formats the chain's, so the two logs are comparable.
    formatted = {
        key: f"{value:.4f}" for key, value in dict(final).items()
    }
    logged = app.basicComponent.debugLogger.info.call_args_list[-1]
    assert formatted["finalResult"] in logged.args[1]
