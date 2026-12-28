"""taskExecutor initTask factory (naive tasks only — yolov7 needs torch)."""

from __future__ import annotations


def test_init_task_naive_factories(fake_env, utils_importer):
    utils_importer("taskExecutor")
    from utils.taskExecutor.tools.initTask import initTask

    assert initTask("NaiveFormula0") is not None
    assert initTask("NaiveFormula1") is not None
    assert initTask("NaiveFormula2") is not None
    assert initTask("NaiveFormula3") is not None


def test_init_task_unknown_returns_none(fake_env, utils_importer):
    utils_importer("taskExecutor")
    from utils.taskExecutor.tools.initTask import initTask

    assert initTask("bogus") is None
