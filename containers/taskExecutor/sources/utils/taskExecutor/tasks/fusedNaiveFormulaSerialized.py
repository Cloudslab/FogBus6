"""The fused fast path as a single deployed task.

Why this file exists
--------------------
The deployed ``NaiveFormulaSerialized`` application runs each step of the chain
in its own fresh interpreter: one dispatch per task, one actor-side
receive -> finish cost per task, and one inter-process handoff per dependency
edge. For the W1 micro workload the work is microseconds and those three terms
are milliseconds, so the chain's latency is coordination, not computation. The
fused fast path is a *different execution mode* of the same computation: one
task that runs all four steps in its own process, so a request pays one
dispatch, one receive -> finish and zero hops.

This is the deployed-runtime counterpart of
``fogbus6_core/executor/fused.py``. It imports nothing from ``fogbus6_core``
because the container tree does not ship it; the two are reconciled by
``tests/test_fogbus6_fused_task.py`` instead of by a shared import.

Fidelity
--------
The four steps are the *vendored* implementations, imported and called in the
same order over the same payload object, so the arithmetic cannot drift from
the four-process chain. That matters more than it looks: ``NaiveFormula2``
does **not** increment ``a``/``b``/``c`` while ``NaiveFormula0`` and
``NaiveFormula1`` do, so a hand-written re-implementation that "cleans up" the
asymmetry would compute a different answer. Delegating to the same classes
makes that impossible.
"""

from .base import BaseTask
from .naiveFormula0 import NaiveFormula0
from .naiveFormula1 import NaiveFormula1
from .naiveFormula2 import NaiveFormula2
from .naiveFormula3 import NaiveFormula3


class FusedNaiveFormulaSerialized(BaseTask):
    """Run ``NaiveFormula0 -> 1 -> 2 -> 3`` in this task's own process."""

    def __init__(self):
        super().__init__(
            taskID=112, taskName='FusedNaiveFormulaSerialized')
        # The chain instances are created once per task process, exactly as the
        # deployed runtime creates one task instance per interpreter. They are
        # stateless apart from NaiveFormula3's cache, which it refills from
        # ``inputData`` on every call.
        self.chain = (
            NaiveFormula0(),
            NaiveFormula1(),
            NaiveFormula2(),
            NaiveFormula3(),
        )

    def exec(self, inputData):
        for task in self.chain:
            inputData = task.exec(inputData)
        return inputData
