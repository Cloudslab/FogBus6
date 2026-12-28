"""taskExecutor naive formula tasks — pure arithmetic exec()."""

from __future__ import annotations


def test_naive_formula0_sum(fake_env, utils_importer):
    utils_importer("taskExecutor")
    from utils.taskExecutor.tasks.naiveFormula0 import NaiveFormula0

    out = NaiveFormula0().exec({"a": 1, "b": 2, "c": 3})
    assert out["resultPart0"] == 6
    assert (out["a"], out["b"], out["c"]) == (2, 3, 4)


def test_naive_formula1(fake_env, utils_importer):
    utils_importer("taskExecutor")
    from utils.taskExecutor.tasks.naiveFormula1 import NaiveFormula1

    out = NaiveFormula1().exec({"a": 2, "b": 1, "c": 1})
    assert out["resultPart1"] == 2.0  # a*a/(b*b+c*c)


def test_naive_formula2(fake_env, utils_importer):
    utils_importer("taskExecutor")
    from utils.taskExecutor.tasks.naiveFormula2 import NaiveFormula2

    # 1/a + 2/b + 3/c
    out = NaiveFormula2().exec({"a": 1, "b": 2, "c": 3})
    assert out["resultPart2"] == 1.0 + 1.0 + 1.0
