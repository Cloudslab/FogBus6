"""Execution plane: the standard distributed path and the fused fast path.

Two ways to run the same DAG, and one report shape so they can be compared
field by field:

``tasks``
    What each task *does*: faithful ports of the vendored ``NaiveFormula``
    chain, an artificial :class:`~fogbus6_core.executor.tasks.BusyTask` for
    sweeping task size, and the registry that refuses unknown names.
``standard``
    The distributed path as deployed: one process and one dispatch per task,
    one inter-process hop per dependency edge, per-task receive work. Modelled
    and recorded rather than spawned, and provably the twin's recurrence when
    the extra terms are zero.
``fused``
    The whole DAG in one process on one trusted actor: one dispatch, zero hops.
    Selected by ``PramanaGate`` when the placement range is below the minimum
    detectable difference.

The comparison these exist for is ``fused.makespan_ms / standard.makespan_ms``
on the 4-task 8 us chain -- measured by the test suite, never assumed here.
"""

from __future__ import annotations

from fogbus6_core.executor.fused import (
    FusedFastPathExecutor,
    FusedModeHostError,
    FusedPlan,
    fused_charged_ms,
    fused_predicted_ms,
    plan_fused,
)
from fogbus6_core.executor.standard import (
    HOP_MS_MEASURED_LOOPBACK,
    HOP_SCOPE_HOST,
    HOP_SCOPE_PROCESS,
    LIVE_4_TASK_BAND_MS,
    LIVE_4_TASK_MEDIAN_MS,
    RECEIVE_MS_MEASURED,
    RECEIVE_MS_MEASURED_HIGH,
    RECEIVE_MS_MEASURED_LOW,
    CostProfile,
    RunReport,
    StandardExecutor,
    TaskTiming,
)
from fogbus6_core.executor.tasks import (
    NAIVE_FORMULA_CHAIN,
    BusyTask,
    DuplicateTaskRegistrationError,
    MalformedTaskInputError,
    MissingTaskImplementationError,
    NaiveFormula0,
    NaiveFormula1,
    NaiveFormula2,
    NaiveFormula3,
    TaskRegistry,
    TaskRegistryError,
    TaskRuntime,
    UnknownTaskNameError,
)

__all__ = [
    # tasks
    "NAIVE_FORMULA_CHAIN",
    "BusyTask",
    "DuplicateTaskRegistrationError",
    "MalformedTaskInputError",
    "MissingTaskImplementationError",
    "NaiveFormula0",
    "NaiveFormula1",
    "NaiveFormula2",
    "NaiveFormula3",
    "TaskRegistry",
    "TaskRegistryError",
    "TaskRuntime",
    "UnknownTaskNameError",
    # standard path
    "HOP_MS_MEASURED_LOOPBACK",
    "HOP_SCOPE_HOST",
    "HOP_SCOPE_PROCESS",
    "LIVE_4_TASK_BAND_MS",
    "LIVE_4_TASK_MEDIAN_MS",
    "RECEIVE_MS_MEASURED",
    "RECEIVE_MS_MEASURED_HIGH",
    "RECEIVE_MS_MEASURED_LOW",
    "CostProfile",
    "RunReport",
    "StandardExecutor",
    "TaskTiming",
    # fused path
    "FusedFastPathExecutor",
    "FusedModeHostError",
    "FusedPlan",
    "fused_charged_ms",
    "fused_predicted_ms",
    "plan_fused",
]
