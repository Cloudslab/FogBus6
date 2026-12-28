"""User NaiveFormulaParallelized._run: input-driven submission + result loop."""

from __future__ import annotations

from queue import Queue
from unittest.mock import MagicMock


def test_parallelized_run_submits_and_formats(
    fake_env, utils_importer, monkeypatch
):
    utils_importer("user")
    from utils.user.applications.naiveFormulaParallelized import (
        NaiveFormulaParallelized,
    )

    app = NaiveFormulaParallelized.__new__(NaiveFormulaParallelized)
    app.basicComponent = MagicMock()
    app.appName = "NaiveFormulaParallelized"
    app.dataToSubmit = Queue()
    app.resultForActuator = Queue()
    app.responseTime = MagicMock()
    app.responseTimeCount = 0

    monkeypatch.setattr("builtins.input", lambda prompt="": "1")
    app.resultForActuator.put({"finalResult": 10, "r0": 1.23456})

    app._run()

    assert app.responseTimeCount == 1
    assert app.dataToSubmit.get() == {"a": 1, "b": 1, "c": 1}
    app.responseTime.update.assert_called_once()
